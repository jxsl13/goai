//go:build darwin && cgo

package gpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// Deep drafts put rows from the draft's own output into its cache. After the
// target has accepted them, the cache must hold the same rows as without
// drafts, also when the slot continues as the next turn of a chat.
func TestMTPDeepDraftsKeepCache(t *testing.T) {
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
	// Distinct residuals, varied output and a draft that depends on its input
	// make a misplaced row visible. The fixture's merge weight is zero.
	merge := fmt.Sprintf("blk.%d.nextn.eh_proj.weight", testutil.Qwen35Fixture.Layers)
	rng := rand.New(rand.NewPCG(1, 2))
	for _, name := range []string{"token_embd.weight", "output.weight", merge} {
		w := raw.Tensors[name]
		if w.GGType != 8 {
			t.Fatalf("%s has type %v, want Q8_0", name, w.GGType)
		}
		w.Data = make([]byte, len(w.Data))
		for i := range w.Data {
			w.Data[i] = byte(rng.IntN(256))
		}
		for i := 0; i < len(w.Data); i += 34 {
			binary.LittleEndian.PutUint16(w.Data[i:], 0x2400) // scale 1/64
		}
		raw.Tensors[name] = w
	}
	model, err := NewBatchedQuantMetalFromGGUF(raw, 3, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	b := model.(*batchedMetalDecoder)
	if err := b.enableMTP(); err != nil {
		t.Fatal(err)
	}
	prefill := func(s gpudecode.BatchSequence, ids []int) int32 {
		t.Helper()
		rows := make([]int32, len(ids))
		for i, id := range ids {
			rows[i] = int32(id)
		}
		picks, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{rows})
		if err != nil {
			t.Fatal(err)
		}
		return picks[0]
	}
	prompt := []int{5, 6, 8, 4, 17}
	reference := b.newSequenceForMTP(nil)
	greedy := append(slices.Clone(prompt), int(prefill(reference, prompt)))
	for len(greedy) < 40 {
		picks, _, err := b.decodeBesideMTP([]gpudecode.BatchSequence{reference}, []int32{int32(greedy[len(greedy)-1])})
		if err != nil {
			t.Fatal(err)
		}
		greedy = append(greedy, int(picks[0]))
	}
	reference.Release()
	b.dropSlotPrefix(reference.(*metalBatchSequence).slot)
	if distinct := slices.Compact(slices.Sorted(slices.Values(greedy))); len(distinct) < 8 {
		t.Fatalf("the fixture only emits %v", distinct)
	}
	check := func(name string, seq gpudecode.BatchSequence, history []int) {
		t.Helper()
		if err := b.settleMTP(); err != nil {
			t.Fatal(err)
		}
		s := seq.(*metalBatchSequence)
		cold := b.newSequenceForMTP(nil).(*metalBatchSequence)
		defer cold.Release()
		prefill(cold, prompt)
		for _, id := range history[len(prompt):] {
			prefill(cold, []int{id})
		}
		if s.length != cold.length || s.mtp == nil || s.mtp.position < s.length-1 {
			t.Fatalf("%s: length %d, draft state %+v, want length %d", name, s.length, s.mtp, cold.length)
		}
		cold.mtp.position = s.mtp.position
		got, want := draftKV(t, b.mtp.draft, s), draftKV(t, b.mtp.draft, cold)
		// Passes of other widths may round the last binary16 digit differently.
		if !slices.EqualFunc(got, want, func(x, y float32) bool {
			return math.Abs(float64(x-y)) <= 2e-3*math.Abs(float64(y))+1e-6
		}) {
			t.Fatalf("%s: the draft cache differs from that without drafts", name)
		}
	}
	draft := func(seqs []gpudecode.BatchSequence, tokens []int32, depths []int) [][]int {
		t.Helper()
		if err := b.prepare(seqs, tokens); err != nil {
			t.Fatal(err)
		}
		windows, _, err := b.draftMTP(tokens, depths)
		if err != nil {
			t.Fatal(err)
		}
		return windows
	}
	// A chained draft continues from the output of its own slot, also when an
	// earlier slot stops drafting first.
	var alone, grouped []int
	for _, group := range []bool{false, true} {
		first, second := b.newSequenceForMTP(nil), b.newSequenceForMTP(nil)
		prefill(first, []int{9, 3, 22})
		prefill(second, prompt)
		if group {
			grouped = draft([]gpudecode.BatchSequence{first, second}, []int32{1, 7}, []int{1, 3})[1]
		} else {
			alone = draft([]gpudecode.BatchSequence{second}, []int32{7}, []int{3})[0]
		}
		first.Release()
		second.Release()
	}
	if len(alone) != 4 || !slices.Equal(grouped, alone) {
		t.Fatalf("drafts %v beside another slot, %v alone", grouped, alone)
	}
	hidden := b.newSequenceForMTP(nil)
	prefill(hidden, prompt)
	draft([]gpudecode.BatchSequence{hidden}, []int32{7}, []int{1})
	from, to := make([]float32, b.model.d), make([]float32, b.model.d)
	if err := firstErr(b.mtp.draft.mo.b.DownloadF32(from), b.mtp.inputs.b.DownloadF32(to)); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(from, to) {
		t.Fatal("the next draft does not continue from the output before the final norm")
	}
	hidden.Release()
	// The draft cache ends with the context.
	last := b.newSequenceForMTP(nil)
	long := make([]int, 125)
	for i := range long {
		long[i] = i % 23
	}
	prefill(last, long)
	if w := draft([]gpudecode.BatchSequence{last}, []int32{7}, []int{3})[0]; len(w) != 4 {
		t.Fatalf("window %v with three free rows", w)
	}
	last.Release()
	last = b.newSequenceForMTP(nil)
	prefill(last, append(long, 5))
	if w := draft([]gpudecode.BatchSequence{last}, []int32{7}, []int{3})[0]; len(w) != 3 {
		t.Fatalf("window %v with two free rows", w)
	}
	last.Release()

	for depth := 1; depth <= maxMTPDepth; depth++ {
		other := b.newSequenceForMTP(nil)
		prefill(other, []int{9, 3})
		seq := b.newSequenceForMTP(prompt)
		prefill(seq, prompt)
		history := slices.Clone(prompt)
		pending := int32(greedy[len(prompt)])
		cycle := func(depth int) {
			t.Helper()
			active := []gpudecode.BatchSequence{other, seq}
			windows := draft(active, []int32{1, pending}, []int{1, depth})
			if len(windows[0]) != 2 || len(windows[1]) != depth+1 {
				t.Fatalf("depth %d: windows %v", depth, windows)
			}
			// The untrained head is never right, so replace what it drafted.
			copy(windows[1], greedy[len(history):])
			out, err := b.verifyDrafts(active, windows)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(out[1], greedy[len(history)+1:][:depth+1]) {
				t.Fatalf("depth %d: emitted %v after %v", depth, out[1], windows[1])
			}
			history = append(history, windows[1]...)
			pending = int32(out[1][depth])
		}
		cycle(depth)
		check("one cycle", seq, history)
		cycle(depth)
		cycle(maxMTPDepth + 1 - depth) // a window of another size follows
		cycle(depth)
		check("changing depth", seq, history)
		cycle(depth)
		seq.(*metalBatchSequence).RememberConsumed(history)
		seq.Release()
		// Another slot reuses the captured rows before the chat continues.
		third := b.newSequenceForMTP(nil)
		if third.(*metalBatchSequence).slot == seq.(*metalBatchSequence).slot {
			t.Fatal("the free slot was not preferred")
		}
		prefill(third, []int{2, 30, 1, 12, 13, 14, 15, 16})
		third.Release()
		next := append(slices.Clone(history), int(pending), 11)
		seq = b.newSequenceForMTP(next)
		if seq.Len() != len(history) {
			t.Fatalf("depth %d: the next turn reuses %d of %d tokens", depth, seq.Len(), len(history))
		}
		prefill(seq, next[len(history):])
		check("next turn", seq, next)
		// Two passes without a draft lose the residual of the first.
		if _, err := b.verifyDrafts([]gpudecode.BatchSequence{other, seq}, [][]int{{1, 2}, {1}}); err != nil {
			t.Fatal(err)
		}
		if lag := seq.(*metalBatchSequence); lag.mtp == nil || lag.length-lag.mtp.position != 1 {
			t.Fatalf("draft state %+v at length %d after one step without a draft", lag.mtp, lag.length)
		}
		if _, err := b.verifyDrafts([]gpudecode.BatchSequence{other, seq}, [][]int{{1, 2}, {1}}); err != nil {
			t.Fatal(err)
		}
		if seq.(*metalBatchSequence).mtp != nil {
			t.Fatal("kept a draft cache whose residuals are gone")
		}
		seq.Release()
		other.Release()
	}
}
