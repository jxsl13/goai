//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

var streamedNames = [3]string{"gate", "up", "down"}

// writeExperts writes random expert banks and opens the file.
func writeExperts(t *testing.T, experts, hidden, dim int, gate, down gguf.QuantType) (*gguf.RawFileHandle, string) {
	t.Helper()
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	rng := rand.New(rand.NewPCG(uint64(gate), uint64(down)))
	random := func(shape ...int) *tensor.Tensor {
		values := make([]float32, shape[0]*shape[1]*shape[2])
		for i := range values {
			values[i] = float32(rng.NormFloat64()) * 0.1
		}
		return tensor.WrapFloat32(shape, values)
	}
	path := filepath.Join(t.TempDir(), "experts.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	err = gguf.WriteQuantized(f, &gguf.File{Metadata: map[string]any{}, Tensors: map[string]*tensor.Tensor{
		"gate": random(experts, hidden, dim), "up": random(experts, hidden, dim), "down": random(experts, dim, hidden),
	}}, map[string]gguf.QuantType{"gate": gate, "up": gate, "down": down})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw, path
}

// expertBatch holds the input of one recorded batch.
type expertBatch struct{ x, scores, residual []float32 }

func randomExpertBatch(rng *rand.Rand, rows, dim, experts int) expertBatch {
	b := expertBatch{make([]float32, rows*dim), make([]float32, rows*experts), make([]float32, rows*dim)}
	for i := range b.x {
		b.x[i], b.residual[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
	}
	for i := range b.scores {
		// Low experts are selected more often.
		b.scores[i] = float32(rng.NormFloat64()) - 2*float32(i%experts)/float32(experts)
	}
	return b
}

func runExperts(t *testing.T, bank gpudecode.Weight, b expertBatch, rows, topK int, selected []int) []float32 {
	t.Helper()
	out, err := tryExperts(t, bank, b, rows, topK, selected)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func tryExperts(t *testing.T, bank gpudecode.Weight, b expertBatch, rows, topK int, selected []int) ([]float32, error) {
	t.Helper()
	rec, err := metal.Backend{}.NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	x, scores := profileBuffer(t, b.x), profileBuffer(t, b.scores)
	// Work that was recorded earlier must be complete before the experts run.
	source, residual := profileBuffer(t, b.residual), profileBuffer(t, make([]float32, len(b.residual)))
	if err := rec.Blit(source, 0, residual, 0, len(b.residual)); err != nil {
		t.Fatal(err)
	}
	if err := rec.(interface{ Barrier() error }).Barrier(); err != nil {
		t.Fatal(err)
	}
	if selected == nil {
		err = rec.(gpudecode.MoERecorder).MoEAdd(x, scores, residual, nil, bank, rows, topK, false, false, 1)
	} else {
		err = rec.(interface {
			MoEAddSelected(x, logits, residual, selectionBias gpudecode.Buffer, weights gpudecode.Weight,
				rows int, selected []int, topK int, raw, sigmoid bool, scale float32) error
		}).MoEAddSelected(x, scores, residual, nil, bank, rows, selected, topK, false, false, 1)
	}
	if err != nil {
		return nil, err
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b.residual))
	return out, residual.DownloadF32(out)
}

// A failed read must not leave the cache with experts that never arrived.
func TestStreamedExpertsRecoverFromReadError(t *testing.T) {
	const experts, topK, dim, hidden = 32, 4, 256, 256
	raw, path := writeExperts(t, experts, hidden, dim, gguf.Q4_K, gguf.Q4_K)
	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	resident, err := metal.Backend{}.MapDecodeMoEExperts(raw, streamedNames)
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	stream, err := metal.Backend{}.NewExpertStream(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	bank, err := stream.MapExperts(streamedNames)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	b := randomExpertBatch(rand.New(rand.NewPCG(3, 4)), 1, dim, experts)
	want := runExperts(t, resident, b, 1, topK, nil)
	if err := os.Truncate(path, 1024); err != nil {
		t.Fatal(err)
	}
	if _, err := tryExperts(t, bank, b, 1, topK, nil); err == nil {
		t.Fatal("a short file gave experts")
	}
	if err := os.WriteFile(path, content, 0o600); err != nil {
		t.Fatal(err)
	}
	got := runExperts(t, bank, b, 1, topK, nil)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("value %d after a failed read: %g, want %g", i, got[i], want[i])
		}
	}
}

func TestStreamedExpertsMatchResident(t *testing.T) {
	const experts, topK, dim, hidden = 32, 4, 256, 256
	for _, qt := range [][2]gguf.QuantType{
		{gguf.Q4_K, gguf.Q5_K}, {gguf.Q5_K, gguf.Q6_K}, {gguf.Q6_K, gguf.Q6_K}, {gguf.Q8_0, gguf.Q8_0},
	} {
		t.Run(fmt.Sprintf("%d-%d", qt[0], qt[1]), func(t *testing.T) {
			raw, _ := writeExperts(t, experts, hidden, dim, qt[0], qt[1])
			resident, err := metal.Backend{}.MapDecodeMoEExperts(raw, streamedNames)
			if err != nil {
				t.Fatal(err)
			}
			defer resident.Close()
			expertBytes := uint64(0)
			for _, name := range streamedNames {
				expertBytes += uint64(len(raw.Tensors[name].Data) / experts)
			}
			for _, slots := range []int{experts, 13, topK} {
				stream, err := metal.Backend{}.NewExpertStream(raw, slots)
				if err != nil {
					t.Fatal(err)
				}
				bank, err := stream.MapExperts(streamedNames)
				if err != nil {
					t.Fatal(err)
				}
				rng := rand.New(rand.NewPCG(7, uint64(slots)))
				for _, rows := range []int{1, 1, 2, 300, 1, 40, 3, 9, 64, 1} {
					b := randomExpertBatch(rng, rows, dim, experts)
					var selected []int
					if rows == 64 {
						selected = []int{0, 1, 63}
					}
					want := runExperts(t, resident, b, rows, topK, selected)
					got := runExperts(t, bank, b, rows, topK, selected)
					if slots == experts && !slices.Equal(got, want) {
						t.Fatalf("%d rows with every expert in memory differ from the resident bank", rows)
					}
					changed := false
					for i := range want {
						if !(math.Abs(float64(got[i]-want[i])) <= 1e-4*(1+math.Abs(float64(want[i])))) {
							t.Fatalf("%d slots, %d rows, value %d: %g, want %g", slots, rows, i, got[i], want[i])
						}
						changed = changed || math.Abs(float64(want[i]-b.residual[i])) > 1e-3
					}
					if !changed {
						t.Fatal("the experts add nothing")
					}
				}
				stats := stream.Stats()
				if stats.Hits == 0 || stats.Misses < uint64(slots) || stats.BytesRead != stats.Misses*expertBytes {
					t.Fatalf("%d slots: %+v", slots, stats)
				}
				if slots == experts && stats.Misses != experts {
					t.Fatalf("read %d experts, want each of %d once", stats.Misses, experts)
				}
				if err := bank.Close(); err != nil {
					t.Fatal(err)
				}
				if err := stream.Close(); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

// Every row selects both cached and missing experts. Their grouped outputs
// must return to the original route order even across the two submissions.
func TestStreamedExpertsMixedGroupedPass(t *testing.T) {
	const experts, slots, topK, dim, rows = 32, 8, 4, 256, 129
	raw, _ := writeExperts(t, experts, dim, dim, gguf.Q4_K, gguf.Q5_K)
	dev := metal.Backend{}
	stream, err := dev.NewExpertStream(raw, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	bank, err := stream.MapExperts(streamedNames)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	resident, err := dev.MapDecodeMoEExperts(raw, streamedNames)
	if err != nil {
		t.Fatal(err)
	}
	defer resident.Close()
	rng := rand.New(rand.NewPCG(45, 83))
	warm := randomExpertBatch(rng, 1, dim, experts)
	clear(warm.scores)
	for i := range topK {
		warm.scores[i] = float32(i + 1)
	}
	runExperts(t, bank, warm, 1, topK, nil)
	before := stream.Stats()
	batch := randomExpertBatch(rng, rows, dim, experts)
	clear(batch.scores)
	for row := range rows {
		for i := range topK {
			expert := (row+i/2)%topK + (i%2)*topK
			batch.scores[row*experts+expert] = float32(topK - i)
		}
	}
	want := runExperts(t, resident, batch, rows, topK, nil)
	got := runExperts(t, bank, batch, rows, topK, nil)
	if !slices.Equal(got, want) {
		t.Fatal("mixed pass differs from resident execution")
	}
	after := stream.Stats()
	if after.Hits-before.Hits != topK || after.Misses-before.Misses != topK || after.BytesRead != 2*before.BytesRead {
		t.Fatalf("unexpected reads: before %+v after %+v", before, after)
	}
	if !slices.Equal(runExperts(t, bank, batch, rows, topK, nil), want) || stream.Stats().BytesRead != after.BytesRead {
		t.Fatal("replaying the cached experts changed outputs or reloaded weights")
	}
}

// The same 16 experts fit in one partial bank and require multiple
// passes in the other. Capacity must not change the wide Q8 reduction.
func TestStreamedExpertsQ8Capacity(t *testing.T) {
	const experts, topK, dim, rows = 32, 4, 256, 32
	raw, _ := writeExperts(t, experts, dim, dim, gguf.Q8_0, gguf.Q8_0)
	batch := randomExpertBatch(rand.New(rand.NewPCG(4, 9)), rows, dim, experts)
	clear(batch.scores)
	for row := range rows {
		for i := range topK {
			batch.scores[row*experts+(row*topK+i)%16] = float32(i + 1)
		}
	}
	var want []float32
	for _, slots := range []int{8, 24, experts} {
		stream, err := metal.Backend{}.NewExpertStream(raw, slots)
		if err != nil {
			t.Fatal(err)
		}
		defer stream.Close()
		bank, err := stream.MapExperts(streamedNames)
		if err != nil {
			t.Fatal(err)
		}
		defer bank.Close()
		group := bank.(interface{ GroupsExpertRows(int, int) bool })
		if group.GroupsExpertRows(rows-1, topK) || group.GroupsExpertRows(rows, topK) != (slots < experts) {
			t.Fatalf("unexpected grouping with %d slots", slots)
		}
		got := runExperts(t, bank, batch, rows, topK, nil)
		if stream.Stats().Misses != 16 {
			t.Fatalf("expected 16 experts with %d slots", slots)
		}
		if want == nil {
			want = got
			continue
		}
		if slots < experts && !slices.Equal(got, want) {
			t.Fatalf("capacity changed grouped Q8 output with %d slots", slots)
		}
		for i, v := range got {
			if !(math.Abs(float64(v-want[i])) <= 1e-4*(1+math.Abs(float64(want[i])))) {
				t.Fatalf("slots=%d output %d: %g vs %g", slots, i, v, want[i])
			}
		}
	}
}
