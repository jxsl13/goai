//go:build darwin && cgo

package gpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// A cycle leaves the copies for the next draft to a later submission. Every
// path that reads or replaces draft state must see them all the same, so
// compare with a decoder that copies at once.
func TestMTPCarryWaitsForNextSubmission(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	raw.Metadata["qwen35.context_length"] = uint32(128)
	if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, testutil.Qwen35Fixture.Dim); err != nil {
		t.Fatal(err)
	}
	type result struct {
		tokens []int
		tail   []float32
	}
	run := func(settle bool) (out []result, accepted, rejected int) {
		model, err := NewBatchedQuantMetalFromGGUF(raw, 3, 128)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Close()
		b := model.(*batchedMetalDecoder)
		if err := b.enableMTP(); err != nil {
			t.Fatal(err)
		}
		submissions := 0
		for _, ops := range []*backendOps{&b.model.ops, &b.mtp.draft.ops} {
			for _, acquire := range []*func() (recorder, error){&ops.newRecorder, &ops.newDecodeRecorder} {
				if plain := *acquire; plain != nil {
					*acquire = func() (recorder, error) {
						submissions++
						return plain()
					}
				}
			}
		}
		check := func(err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
			if settle {
				if err := firstErr(b.settleFolds(), b.settleMTP()); err != nil {
					t.Fatal(err)
				}
			}
		}
		record := func(tokens ...int) {
			t.Helper()
			// Only draft passes and explicit reads settle the copies.
			pending := slices.Clone(b.mtp.pending)
			tail := make([]float32, 2*b.model.d*3)
			if err := b.settleMTP(); err != nil {
				t.Fatal(err)
			}
			if err := b.mtp.tail.DownloadF32(tail); err != nil {
				t.Fatal(err)
			}
			if !settle && len(pending) == 0 {
				t.Fatal("no copies were waiting")
			}
			out = append(out, result{tokens, tail})
		}
		first, second := b.newSequenceForMTP(nil), b.newSequenceForMTP(nil)
		next, err := b.Prefill([]gpudecode.BatchSequence{first, second}, [][]int32{{5, 6, 8}, {4, 17, 1, 24}})
		check(err)
		cycle := func(seqs ...gpudecode.BatchSequence) []int {
			t.Helper()
			enabled := make([]bool, len(seqs))
			for i := range enabled {
				enabled[i] = true
			}
			before := submissions
			verified, proposed, err := b.verifyMTP(seqs, next[:len(seqs)], enabled)
			if err != nil {
				t.Fatal(err)
			}
			all := true
			var ids []int
			for i, v := range verified {
				if !proposed[i] {
					t.Fatalf("slot %d did not draft", i)
				}
				all = all && len(v) == 2
				ids = append(ids, v...)
				next[i] = int32(v[len(v)-1])
			}
			if all {
				accepted++
			} else {
				rejected++
			}
			if got := submissions - before; !settle && got != 2 {
				t.Fatalf("%d submissions, want 2 with accepted=%v", got, all)
			}
			check(nil)
			return ids
		}
		for range 12 {
			cycle(first, second)
		}
		record(cycle(first, second)...)

		// An ordinary step overwrites the captured rows.
		cycle(first, second)
		picks, _, err := b.decodeBesideMTP([]gpudecode.BatchSequence{first, second}, next)
		check(err)
		copy(next, picks)
		record(cycle(first, second)...)

		// So does a prompt in another slot.
		cycle(first, second)
		third := b.newSequenceForMTP(nil)
		_, err = b.Prefill([]gpudecode.BatchSequence{third}, [][]int32{{9, 8, 7}})
		check(err)
		third.Release()
		record(cycle(first, second)...)

		// A fork copies the residuals to a slot of its own.
		cycle(first, second)
		third = b.newSequenceForMTP(nil)
		check(b.forkPromptPrefixes([]promptPrefixFork{{source: first, target: third, length: first.Len()}}))
		record(cycle(first, second)...)

		// A slot can be reused before its copies ran.
		cycle(first, second)
		third.Release()
		second.Release()
		second = b.newSequenceForMTP(nil)
		pick, err := b.Prefill([]gpudecode.BatchSequence{second}, [][]int32{{3, 2, 30, 1}})
		check(err)
		next[1] = pick[0]
		record(cycle(first, second)...)

		// A saved prompt state includes the residuals and recurrent states.
		cycle(first, second)
		state, err := b.model.ops.scratchBuffer(int(b.snapshotBytes() / 4))
		if err != nil {
			t.Fatal(err)
		}
		defer state.Release()
		check(b.copyPromptState(state, first.(*metalBatchSequence).slot, true, false))
		host := make([]float32, b.snapshotBytes()/4)
		if err := state.DownloadF32(host); err != nil {
			t.Fatal(err)
		}
		out = append(out, result{nil, host})
		return out, accepted, rejected
	}
	compare := func(name string, accept bool) {
		t.Helper()
		want, _, _ := run(true)
		got, accepted, rejected := run(false)
		if accept != (accepted > 0) || accept == (rejected > 0) {
			t.Fatalf("%s: %d accepted and %d rejected cycles", name, accepted, rejected)
		}
		for i := range want {
			if !slices.Equal(got[i].tokens, want[i].tokens) || !slices.Equal(got[i].tail, want[i].tail) {
				t.Errorf("%s, step %d: later copies changed the tokens or the draft state", name, i)
			}
		}
	}
	// The fixture drafts token zero, which the target rejects. With an empty
	// output matrix the target selects token zero as well.
	compare("rejected", false)
	head := raw.Tensors["output.weight"]
	head.Data = make([]byte, len(head.Data))
	raw.Tensors["output.weight"] = head
	compare("accepted", true)
}
