//go:build darwin && cgo

package gpu

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
)

func TestProfileMetalBatchStep(t *testing.T) {
	if !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp counters")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		for _, paged := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/paged%t", arch, paged), func(t *testing.T) {
				const limit = 64
				raw := batchPrefixFixture(t, arch, limit)
				options := []MetalBatchOption{WithMetalBatchWeightCache(true)}
				if paged {
					if !(metal.Backend{}).PagedF16KVAvailable() {
						t.Skip("requires tier-2 Metal")
					}
					options = append(options, WithMetalKVPoolTokens(4*limit))
				}
				open := func() (*batchedMetalDecoder, []gpudecode.BatchSequence) {
					t.Helper()
					dec, err := NewBatchedMetalFromGGUF(raw, 4, limit, options...)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(dec.Close)
					active := make([]gpudecode.BatchSequence, 4)
					prompts := make([][]int32, 4)
					for i := range active {
						active[i] = dec.NewSequence()
						t.Cleanup(active[i].Release)
						for j := range 31 - i {
							prompts[i] = append(prompts[i], int32(1+(j+i)%23))
						}
					}
					if _, err := dec.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts); err != nil {
						t.Fatal(err)
					}
					slices.Reverse(active)
					return dec.(*batchedMetalDecoder), active
				}
				d, active := open()
				ref, control := open()
				tokens := []int32{4, 5, 6, 7}
				download := func(l gpudecode.BatchLogits) []float32 {
					t.Helper()
					v := make([]float32, l.Rows()*l.Cols())
					if err := l.DownloadF32(v); err != nil {
						t.Fatal(err)
					}
					return v
				}
				if _, err := d.Decode(active, tokens); err != nil {
					t.Fatal(err)
				}
				if _, err := ref.Decode(control, tokens); err != nil {
					t.Fatal(err)
				}
				if paged && d.nextDecode == nil {
					t.Fatal("expected staged step before profiling")
				}
				for i := range active {
					tokens[i] += 9
				}
				l, p, err := ProfileMetalBatchStep(d, active, tokens, 2048)
				if err != nil {
					t.Fatal(err)
				}
				defer l.Free()
				if d.nextDecode != nil || len(p.Events) == 0 || p.CommandDuration <= 0 || p.TimestampFrequency == 0 || p.OmittedOverflow != 0 {
					t.Fatalf("invalid step profile: staged=%t events=%d duration=%v overflow=%d", d.nextDecode != nil, len(p.Events), p.CommandDuration, p.OmittedOverflow)
				}
				if !slices.ContainsFunc(p.Events, func(e backend.RecorderProfileEvent) bool { return e.Duration > 0 && e.Label != "" }) {
					t.Fatal("no timed encoder")
				}
				expected, err := ref.Logits(control, tokens)
				if err != nil {
					t.Fatal(err)
				}
				defer expected.Free()
				got := download(l)
				if !slices.Equal(got, download(expected)) {
					t.Fatal("profile changed logits across page boundary")
				}
				for i, s := range active {
					if s.Len() != 30+i {
						t.Fatalf("row %d length %d", i, s.Len())
					}
				}
				next, err := d.Logits(active, tokens)
				if err != nil {
					t.Fatal(err)
				}
				defer next.Free()
				want, err := ref.Logits(control, tokens)
				if err != nil {
					t.Fatal(err)
				}
				defer want.Free()
				if !slices.Equal(download(next), download(want)) || !slices.Equal(download(l), got) {
					t.Fatal("continuation changed or retained logits overwritten")
				}
				if paged && d.nextDecode == nil {
					t.Fatal("ordinary staging did not resume")
				}
				short, p, err := ProfileMetalBatchStep(d, active[:1], tokens[:1], 1)
				if err != nil {
					t.Fatal(err)
				}
				defer short.Free()
				if short.Rows() != 1 || p.OmittedOverflow == 0 || len(p.Events) > 1 {
					t.Fatalf("expected capped single-row profile: %+v", p)
				}
			})
		}
	}
}

func TestProfileMetalBatchStepRejectsInvalidInput(t *testing.T) {
	if _, _, err := ProfileMetalBatchStep(nil, nil, nil, 1); err == nil {
		t.Fatal("accepted nil decoder")
	}
	if !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp counters")
	}
	raw := batchPrefixFixture(t, "qwen35", 32)
	dec, err := NewBatchedMetalFromGGUF(raw, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	seq := dec.NewSequence()
	defer seq.Release()
	active := []gpudecode.BatchSequence{seq}
	for _, tc := range []struct {
		token int32
		limit int
	}{{1, 0}, {1, 2049}, {-1, 8}} {
		if l, p, err := ProfileMetalBatchStep(dec, active, []int32{tc.token}, tc.limit); err == nil || l != nil || len(p.Events) > 0 || seq.Len() != 0 {
			t.Fatalf("invalid call changed sequence: %+v", tc)
		}
	}
	d := dec.(*batchedMetalDecoder)
	factory := d.model.ops.newProfilingRecorder
	d.model.ops.newProfilingRecorder = func(int, *backend.RecorderProfile) (recorder, error) { return nil, fmt.Errorf("no counters") }
	if _, _, err := ProfileMetalBatchStep(dec, active, []int32{3}, 32); err == nil {
		t.Fatal("ignored recorder failure")
	}
	d.model.ops.newProfilingRecorder = factory
	if _, err := dec.Decode(active, []int32{3}); err != nil {
		t.Fatal(err)
	}
	dec.Close()
	if _, _, err := ProfileMetalBatchStep(dec, active, []int32{3}, 32); err == nil {
		t.Fatal("accepted closed decoder")
	}
}
