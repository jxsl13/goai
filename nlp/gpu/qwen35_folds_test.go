//go:build darwin && cgo

package gpu

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// The layout names the fixture: "split" and "packed" differ in where the
// output gate is projected, "moe" routes experts.
func foldTestDecoder(t *testing.T, layout string, pool int) *batchedMetalDecoder {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	if pool > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	var path string
	switch layout {
	case "split":
		path = testutil.WriteQwen35GGUF(t)
	case "packed":
		path = testutil.WriteQwen38GGUF(t, true)
	case "moe":
		path = testutil.WriteQwen35MoEGGUF(t)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	raw.Metadata[raw.Metadata["general.architecture"].(string)+".context_length"] = uint32(256)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 3, 256, WithMetalKVPoolTokens(pool))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(dec.Close)
	return dec.(*batchedMetalDecoder)
}

// slotStates reads the recurrent state and history of one slot in each layer.
func slotStates(t *testing.T, b *batchedMetalDecoder, slot int) (out []float32) {
	t.Helper()
	if err := b.settleFolds(); err != nil {
		t.Fatal(err)
	}
	state, history := b.model.qwen35.checkpointSizes()
	for _, layer := range b.model.blocks {
		if layer.dnet == nil {
			continue
		}
		for _, part := range []struct {
			mem  buffer
			size int
		}{{layer.dnet.state, state}, {layer.dnet.history[0], history}} {
			host := make([]float32, len(b.slots)*part.size)
			if err := part.mem.DownloadF32(host); err != nil {
				t.Fatal(err)
			}
			out = append(out, host[slot*part.size:][:part.size]...)
		}
	}
	return out
}

// Drafts of every length are accepted up to every row. The states must follow
// the tokens that an ordinary decoder consumes one by one.
func TestVerifiedRowsAdvanceRecurrentState(t *testing.T) {
	for _, tc := range []struct {
		layout string
		pool   int
	}{{"split", 0}, {"split", 1024}, {"packed", 0}, {"packed", 1024}} {
		t.Run(fmt.Sprintf("%s-pool-%d", tc.layout, tc.pool), func(t *testing.T) {
			drafted, plain := foldTestDecoder(t, tc.layout, tc.pool), foldTestDecoder(t, tc.layout, tc.pool)
			if packed := drafted.model.blocks[0].dnet.z == nil; packed != (tc.layout == "packed") {
				t.Fatalf("packed gate: %v", packed)
			}
			prompts := [][]int32{{5, 6, 8, 2, 1, 25, 16}, {7, 9}}
			var seqs, refs []gpudecode.BatchSequence
			for range prompts {
				seqs, refs = append(seqs, drafted.NewSequence()), append(refs, plain.NewSequence())
			}
			next, err := drafted.Prefill(seqs, prompts)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := plain.Prefill(refs, prompts); err != nil {
				t.Fatal(err)
			}
			checkpoint := drafted.model.qwen35StateFloats()
			for round := range 36 {
				windows, want := make([][]int, 2), make([][]int, 2)
				for i := range windows {
					rows := 1 + (round+3*i)%6
					keep := 1 + (round/6+i)%rows
					windows[i] = []int{int(next[i])}
					for row := range rows {
						pick, err := plain.Decode(refs[i:i+1], []int32{next[i]})
						if err != nil {
							t.Fatal(err)
						}
						next[i] = pick[0]
						want[i] = append(want[i], int(pick[0]))
						if row+1 == keep {
							break
						}
						windows[i] = append(windows[i], int(pick[0]))
					}
					for len(windows[i]) < rows {
						windows[i] = append(windows[i], (int(next[i])+1)%plain.model.v)
					}
				}
				var got [][]int
				if round%3 == 2 {
					// One sequence at a time.
					for i := range windows {
						one, err := drafted.verifyLookupBatch(seqs[i:i+1], windows[i:i+1])
						if err != nil {
							t.Fatal(err)
						}
						got = append(got, slices.Clone(one[0]))
					}
				} else if got, err = drafted.verifyLookupBatch(seqs, windows); err != nil {
					t.Fatal(err)
				}
				for i := range want {
					if !slices.Equal(got[i], want[i]) {
						t.Fatalf("round %d slot %d: verified %v, want %v", round, i, got[i], want[i])
					}
				}
			}
			for slot := range seqs {
				got, want := slotStates(t, drafted, slot), slotStates(t, plain, slot)
				if len(got) != checkpoint {
					t.Fatalf("read %d of %d state values", len(got), checkpoint)
				}
				for i, v := range got {
					if d := math.Abs(float64(v - want[i])); !(d <= 0.012*max(1, math.Abs(float64(want[i])))) {
						t.Fatalf("slot %d value %d: got %g, want %g", slot, i, v, want[i])
					}
				}
			}
		})
	}
}

// Whatever follows a verification must see the advanced states. Compare each
// follower with a decoder that advances them at once.
func TestStateReadersSeeVerifiedRows(t *testing.T) {
	type follower struct {
		name string
		pool []int
		run  func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) (slot int)
	}
	check := func(t *testing.T, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	both := []int{0, 1024}
	for _, f := range []follower{
		{"decode", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			_, err := b.Decode(seqs, []int32{3, 4})
			check(t, err)
			return 0
		}},
		{"verify another", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			_, err := b.verifyLookup(seqs[1], []int{4, 0, 0})
			check(t, err)
			return 0
		}},
		{"prefill another", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			_, err := b.Prefill([]gpudecode.BatchSequence{b.NewSequence()}, [][]int32{{9, 8, 7, 6}})
			check(t, err)
			return 0
		}},
		{"continue prompt", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			_, err := b.Prefill(seqs[:1], [][]int32{{9, 8, 7, 6}})
			check(t, err)
			return 0
		}},
		{"fork", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			target := b.NewSequence()
			check(t, b.forkPromptPrefixes([]promptPrefixFork{{source: seqs[0], target: target, length: seqs[0].Len()}}))
			return target.(*metalBatchSequence).slot
		}},
		{"save", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			state, err := b.model.ops.scratchBuffer(b.model.qwen35StateFloats())
			check(t, err)
			defer state.Release()
			check(t, b.copySlotState(state, 0, false))
			check(t, b.copySlotState(state, 2, true))
			return 2
		}},
		{"restore", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			state, err := b.model.ops.scratchBuffer(b.model.qwen35StateFloats())
			check(t, err)
			defer state.Release()
			check(t, state.UploadF32(make([]float32, b.model.qwen35StateFloats())))
			check(t, b.copySlotState(state, 0, true))
			return 0
		}},
		{"reuse slot", both, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			seqs[0].Release()
			seq := b.NewSequence()
			_, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{{30, 31}})
			check(t, err)
			return seq.(*metalBatchSequence).slot
		}},
		{"merged prompt", []int{1024}, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			check(t, b.prefillMergedExperts(seqs[0], make([]int32, 64), 32, nil))
			return 0
		}},
		{"park prompt", []int{1024}, func(t *testing.T, b *batchedMetalDecoder, seqs []gpudecode.BatchSequence) int {
			state := b.allocatePrefixState()
			check(t, state.b.UploadF32(make([]float32, state.n)))
			for _, seq := range seqs {
				seq.Release()
			}
			// Slot 0 holds a saved prompt. Slot 1 is empty and takes a copy.
			prompt := []int{5, 6, 8}
			b.prefixes = make([]metalSlotPrefix, len(b.slots))
			b.prefixes[0] = metalSlotPrefix{prompt: prompt, live: []int{5, 6, 8, 2, 1}, state: state, used: b.prefixEpoch + 1}
			b.prefixes[2].parked, b.prefixes[2].used = metalPrefixDigest{length: 1}, b.prefixEpoch+2
			last := len(b.paged.free) - 1
			page := b.paged.free[last]
			b.paged.free = b.paged.free[:last]
			b.paged.appendPage(0, page)
			if b.parkPrivatePrompt(0, 0) != 1 || !slices.Equal(b.prefixes[1].live, prompt) {
				t.Fatal("slot 1 did not take the prompt")
			}
			return 1
		}},
	} {
		for _, pool := range f.pool {
			t.Run(fmt.Sprintf("%s/pool-%d", f.name, pool), func(t *testing.T) {
				run := func(atOnce bool) []float32 {
					layout := "split"
					if f.name == "merged prompt" {
						layout = "moe"
					}
					b := foldTestDecoder(t, layout, pool)
					seqs := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
					next, err := b.Prefill(seqs, [][]int32{{5, 6, 8, 2, 1}, {7, 9}})
					check(t, err)
					// The last draft token is wrong in both slots.
					wrong := func(i int) []int { return []int{int(next[i]), 1, 1, 1} }
					_, err = b.verifyLookupBatch(seqs, [][]int{wrong(0), wrong(1)})
					check(t, err)
					if b.folds.recorded || len(b.folds.rows) != 2 {
						t.Fatal("no rows are waiting")
					}
					if atOnce {
						check(t, b.settleFolds())
					}
					return slotStates(t, b, f.run(t, b, seqs))
				}
				if want, got := run(true), run(false); !slices.Equal(got, want) {
					t.Fatal("the states differ")
				}
			})
		}
	}
}

// A failed submission leaves the states of all waiting slots unknown, also of
// slots that it did not decode.
func TestFailedFoldDropsItsSlots(t *testing.T) {
	b := foldTestDecoder(t, "split", 0)
	seqs := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence(), b.NewSequence()}
	next, err := b.Prefill(seqs, [][]int32{{5, 6, 8}, {7, 9}, {4}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.verifyLookupBatch(seqs[:2], [][]int{{int(next[0]), 1}, {int(next[1]), 1}}); err != nil {
		t.Fatal(err)
	}
	failure := errors.New("submission failed")
	plain, decode := b.model.ops.newRecorder, b.model.ops.newDecodeRecorder
	fail := func(acquire func() (recorder, error)) func() (recorder, error) {
		return func() (recorder, error) {
			r, err := acquire()
			if err != nil {
				return nil, err
			}
			return failingFoldRecorder{r.(foldTestRecorder), failure}, nil
		}
	}
	b.model.ops.newRecorder = fail(plain)
	if decode != nil {
		b.model.ops.newDecodeRecorder = fail(decode)
	}
	if err := b.settleFolds(); !errors.Is(err, failure) {
		t.Fatalf("settle: %v", err)
	}
	b.model.ops.newRecorder, b.model.ops.newDecodeRecorder = plain, decode
	for i, seq := range seqs {
		if alive := b.slots[i] == seq.(*metalBatchSequence); alive != (i == 2) {
			t.Fatalf("slot %d alive=%v", i, alive)
		}
	}
	if _, err := b.Decode(seqs[2:], next[2:]); err != nil {
		t.Fatalf("the uninvolved slot: %v", err)
	}
}

type foldTestRecorder interface {
	recorder
	qwen35BatchRecorder
}

type failingFoldRecorder struct {
	foldTestRecorder
	err error
}

func (r failingFoldRecorder) Finish() error { return r.err }
