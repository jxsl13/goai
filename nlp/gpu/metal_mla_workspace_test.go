package gpu

import (
	"errors"
	"testing"
)

func TestMLAPrefillWorkspaceKeepsCapacity(t *testing.T) {
	m := ModelMemory{architecture: "deepseek2", wideMLAPrefill: true, TrainedContext: 131072, Batchable: true,
		KVPerToken: map[kvStorage]int64{kvF16: 32768}, Weights: 64 << 20, ScratchPerRow: 16384}
	const perKey = 32 * 16 * 4
	for _, paged := range []bool{false, true} {
		capacity := MetalMemoryCapacity{Context: 49152}
		if paged {
			capacity.PoolBytes = 2 << 30
		}
		req := MetalMemoryRequest{Paged: paged, Slots: 2, ScratchRows: 256, WeightCacheBytes: 32 << 20}
		frozen := req
		frozen.Context, frozen.PoolBytes = capacity.Context, capacity.PoolBytes
		minimum, err := m.MinimumMetalBudget(frozen)
		if err != nil {
			t.Fatal(err)
		}
		for _, trial := range []struct{ headroom, want int64 }{
			{-1, 0}, {0, 0}, {32769*perKey/4 - 1, 0},
			{32769 * perKey / 4, 32769 * perKey / 4}, {32<<20 + 3, 32 << 20},
			{32769*perKey + 1, 32769 * perKey}, {256 << 20, 49152 * perKey},
		} {
			req.Budget = minimum + trial.headroom
			if got := m.MLAPrefillWorkspace(req, capacity); got != trial.want {
				t.Fatalf("paged %v, headroom %d: got %d, want %d", paged, trial.headroom, got, trial.want)
			}
		}
	}
	req := MetalMemoryRequest{Budget: 8 << 30, Slots: 1, ScratchRows: 512}
	if got := m.MLAPrefillWorkspace(req, MetalMemoryCapacity{Context: 65537}); got != 128<<20 {
		t.Fatalf("maximum workspace = %d", got)
	}
	for _, ctx := range []int{32, 16384} {
		if got := m.MLAPrefillWorkspace(req, MetalMemoryCapacity{Context: ctx}); got != 0 {
			t.Fatalf("context %d: unexpected workspace %d", ctx, got)
		}
	}
}

func TestMediumMLAScoreBudget(t *testing.T) {
	m := ModelMemory{Batchable: true, wideMLAPrefill: true, TrainedContext: 32768,
		KVPerToken: map[kvStorage]int64{kvF16: 32768}, ScratchPerRow: 16384}
	for _, paged := range []bool{false, true} {
		capacity := MetalMemoryCapacity{Context: 32768}
		req := MetalMemoryRequest{Paged: paged, Context: capacity.Context, Slots: 1, ScratchRows: 512, WeightCacheBytes: 32 << 20}
		if paged {
			capacity.PoolBytes = 2 << 30
			req.PoolBytes = capacity.PoolBytes
		}
		minimum, err := m.MinimumMetalBudget(req)
		if err != nil {
			t.Fatal(err)
		}
		const first = 16385 * 16 * 64
		for _, test := range []struct{ spare, want int64 }{{first - 1, 0}, {first, first}, {32 << 20, 32 << 20}, {100 << 20, 64 << 20}} {
			req.Budget = minimum + test.spare
			if got := m.MLAPrefillWorkspace(req, capacity); got != test.want {
				t.Fatalf("paged %v spare %d: got %d want %d", paged, test.spare, got, test.want)
			}
		}
	}
	for _, test := range []struct {
		rows, keys int
		bytes      int64
		want       bool
	}{
		{32, 16384, 64 << 20, false}, {15, 16385, 64 << 20, false}, {16, 16385, 16385*16*64 - 1, false}, {16, 16385, 16385 * 16 * 64, true},
		{128, 24576, 24576*20*64 - 1, false}, {128, 24576, 24576 * 20 * 64, true},
		{9, 32768, 32768 * 9 * 64, true}, {8, 32768, 128 << 20, false}, {32, 32769, 32769 * 8 * 64, true},
	} {
		if got := fitsMLAScoreTile(test.rows, test.keys, test.bytes); got != test.want {
			t.Fatalf("rows %d keys %d budget %d: got %v", test.rows, test.keys, test.bytes, got)
		}
	}
}

type mlaWorkspaceProbe struct {
	mlaLatentRecorder
	ordinary, wide int
	last           buffer
}

func (p *mlaWorkspaceProbe) AttendMLALatentsWithOptions(q, cache, out buffer, sq, sk, h, rank, rope int, scale float32, fast bool, scores buffer) error {
	if fast && scores != nil {
		panic("fast attention received exact workspace")
	}
	if scores != nil {
		p.wide++
		p.last = scores
	} else {
		p.ordinary++
	}
	return nil
}

type mlaTestScoreBuffer struct {
	buffer
	released int
}

func (b *mlaTestScoreBuffer) Release() { b.released++ }

func TestMLAPrefillWorkspaceAllocation(t *testing.T) {
	for _, available := range []bool{true, false} {
		b := new(mlaTestScoreBuffer)
		d := Decoder{mlaScoreBytes: 96 << 20, mlaLatentQ: new(bufSlot), mlaLatentOut: new(bufSlot)}
		allocations := 0
		d.ops.newZeroBuffer = func(n int) (buffer, error) {
			allocations++
			if n != (96<<20)/4 {
				t.Fatalf("float32 elements %d", n)
			}
			if !available {
				return nil, errors.New("budget exhausted")
			}
			return b, nil
		}
		r := new(mlaWorkspaceProbe)
		d.SetFastCachedAttention(true)
		if err := d.attendMLALatents(r, nil, 32, 49152); err != nil {
			t.Fatal(err)
		}
		if allocations != 0 {
			t.Fatal("fast mode allocated the exact workspace")
		}
		d.SetFastCachedAttention(false)
		for _, shape := range [][2]int{{32, 16384}, {8, 49152}, {32, 65537}, {32, 49153}, {32, 49152}} {
			if err := d.attendMLALatents(r, nil, shape[0], shape[1]); err != nil {
				t.Fatal(err)
			}
		}
		if allocations != 1 {
			t.Fatalf("allocations %d", allocations)
		}
		if available {
			if r.ordinary != 4 || r.wide != 2 || r.last != b {
				t.Fatalf("wrong dispatch %+v", r)
			}
		} else if r.ordinary != 6 || r.wide != 0 {
			t.Fatalf("failed allocation dispatch %+v", r)
		}
		d.Release()
		if available && b.released != 1 {
			t.Fatalf("workspace release count %d", b.released)
		}
	}
}
