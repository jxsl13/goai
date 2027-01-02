//go:build darwin && cgo

package gpu

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func qwen35PrefixTestDecoder(t *testing.T, slots int) *Decoder {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(4), WithQwen35PrefixCache(slots))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(d.Release)
	return d
}

func TestQwen35CheckpointRestore(t *testing.T) {
	for _, length := range []int{7, 8} {
		t.Run(fmt.Sprint(length), func(t *testing.T) {
			d, cold := qwen35PrefixTestDecoder(t, 0), qwen35PrefixTestDecoder(t, 0)
			prompt := []int{3, 17, 42, 5, 63, 0, 29, 11}[:length]
			for _, dec := range []*Decoder{d, cold} {
				if _, err := dec.StepNLast(prompt, 0); err != nil {
					t.Fatal(err)
				}
			}
			saved, err := d.CheckpointQwen35()
			if err != nil {
				t.Fatal(err)
			}
			defer saved.Release()
			if saved.Position() != length {
				t.Fatalf("checkpoint position %d, want %d", saved.Position(), length)
			}
			if err := cold.RestoreQwen35(saved); err == nil {
				t.Fatal("foreign checkpoint was accepted")
			}
			// An even batch overwrites the active history slot. An odd
			// batch would leave it intact and could hide a faulty restore.
			if _, err := d.StepNLast([]int{22, 8, 41, 15}, length); err != nil {
				t.Fatal(err)
			}
			newer, err := d.CheckpointQwen35()
			if err != nil {
				t.Fatal(err)
			}
			if err := d.RestoreQwen35(saved); err != nil {
				t.Fatal(err)
			}
			if err := d.RestoreQwen35(newer); err == nil {
				t.Fatal("checkpoint with divergent KV rows survived a rewind")
			}
			got, err := d.Step(50, length)
			if err != nil {
				t.Fatal(err)
			}
			want, err := cold.Step(50, length)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) {
				t.Fatal("restored logits differ from a cold run")
			}
			if _, err := d.Step(9, 0); err != nil {
				t.Fatal(err)
			}
			if err := d.RestoreQwen35(saved); err == nil {
				t.Fatal("checkpoint survived a reset")
			}
		})
	}
}

type qwen35PrefixTestSampler struct {
	first []float64
}

func (s *qwen35PrefixTestSampler) Sample(logits []float64) int {
	if s.first == nil {
		s.first = slices.Clone(logits)
	}
	top := 0
	for i, logit := range logits {
		if logit > logits[top] {
			top = i
		}
	}
	return top
}

func (s *qwen35PrefixTestSampler) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func TestQwen35GenerateReusesCachedPrefix(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 2), qwen35PrefixTestDecoder(t, 0)
	prompt := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34}
	if _, err := d.Generate(prompt, 2, nlp.Greedy()); err != nil {
		t.Fatal(err)
	}
	p := d.qwen35.prefix
	if len(p.entries) != 2 || p.entries[0].Position() != 8 || p.entries[1].Position() != 12 {
		t.Fatalf("cache did not retain the last two prompt boundaries: %v", p.entries)
	}
	oldTip := p.entries[1]
	// Branch after eight tokens. Counting recorders distinguishes one
	// restore, one suffix prefill and one save from a full cold prefill.
	commands := 0
	newRecorder := d.ops.newRecorder
	d.ops.newRecorder = func() (recorder, error) {
		commands++
		return newRecorder()
	}
	prompt[10] = 50
	for _, wantCommands := range []int{3, 1} {
		commands = 0
		warmSampler, coldSampler := &qwen35PrefixTestSampler{}, &qwen35PrefixTestSampler{}
		got, err := d.Generate(prompt, 2, warmSampler)
		if err != nil {
			t.Fatal(err)
		}
		want, err := cold.Generate(prompt, 2, coldSampler)
		if err != nil {
			t.Fatal(err)
		}
		if commands != wantCommands {
			t.Fatalf("used %d prefill/checkpoint commands, want %d", commands, wantCommands)
		}
		if !slices.Equal(got, want) || !slices.Equal(warmSampler.first, coldSampler.first) {
			t.Fatal("cached generation differs from a cold run")
		}
	}
	if err := d.RestoreQwen35(oldTip); err == nil {
		t.Fatal("previous branch's final checkpoint was accepted")
	}
}

func TestQwen35PrefixRespectsColdChunkShapes(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 3), qwen35PrefixTestDecoder(t, 0)
	prompt := []int{3, 17, 42, 5, 63, 0, 29, 11}
	if _, err := d.prefillQwen35(prompt[:6], nil, nil, false); err != nil {
		t.Fatal(err)
	}
	// The cold schedule for six tokens is 3+3, while for eight it is 4+4.
	got := make([]float32, d.Vocab())
	reused, err := d.prefillQwen35(prompt, got, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if reused != 0 {
		t.Fatalf("reused %d tokens from an incompatible chunk schedule", reused)
	}
	want, err := cold.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("prefill logits differ from the cold chunk schedule")
	}
}

func TestQwen35RetainsObservedFork(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 2), qwen35PrefixTestDecoder(t, 0)
	base := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
	sibling := func(token int) []int {
		prompt := slices.Clone(base)
		prompt[10] = token
		return prompt
	}
	b := sibling(21)
	c := sibling(22)
	extension := append(slices.Clone(c), 1, 2, 3, 4)
	near := sibling(23)
	near[18] = 28
	nearAgain := slices.Clone(near)
	nearAgain[18] = 29
	nearThird := slices.Clone(nearAgain)
	nearThird[18] = 30
	ragged := append(slices.Clone(base), 1, 2, 3, 4, 5)
	ragged[0] = 31
	got, want := make([]float32, d.v), make([]float32, cold.v)
	for _, tc := range []struct {
		name      string
		prompt    []int
		hit       int
		positions []int
	}{
		{"cold", base, 0, []int{16, 20}},
		{"learn fork", b, 0, []int{8, 20}},
		{"reuse fork", c, 8, []int{8, 20}},
		{"repeat", c, 20, []int{8, 20}},
		{"extend", extension, 20, []int{20, 24}},
		{"learn again", sibling(23), 0, []int{8, 20}},
		{"first deeper fork", near, 8, []int{8, 20}},
		{"move fork", nearAgain, 8, []int{16, 20}},
		{"reuse later fork", nearThird, 16, []int{16, 20}},
		{"unrelated", ragged[:17], 0, []int{16, 17}},
		{"extend partial chunk", ragged, 16, []int{24, 25}},
	} {
		hit, err := d.prefillQwen35(tc.prompt, got, nil, false)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		var positions []int
		for _, cp := range d.qwen35.prefix.entries {
			positions = append(positions, cp.Position())
		}
		if hit != tc.hit || !slices.Equal(positions, tc.positions) {
			t.Fatalf("%s: reused %d, checkpoints %v; want %d, %v", tc.name, hit, positions, tc.hit, tc.positions)
		}
		if err := cold.StepNLastInto(tc.prompt, 0, want); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s: prompt logits differ from cold prefill", tc.name)
		}
		if err := d.StepInto(3, len(tc.prompt), got); err != nil {
			t.Fatal(err)
		}
		if err := cold.StepInto(3, len(tc.prompt), want); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s: continuation logits differ from cold prefill", tc.name)
		}
	}
}

func TestQwen35GrowingPrefix(t *testing.T) {
	tokens := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
	type step struct {
		length, hit int
		saved       []int
	}
	for _, tc := range []struct {
		name  string
		slots int
		steps []step
	}{
		{"one slot", 1, []step{
			{9, 0, []int{9}}, {11, 0, []int{8}}, {14, 8, []int{8}},
			{15, 8, []int{12}}, {15, 12, []int{12}},
			{15, 12, []int{15}}, {15, 15, []int{15}},
			{17, 0, []int{16}}, {19, 16, []int{16}},
			// A prefix-only checkpoint has no logits for an exact-length hit.
			{16, 0, []int{16}},
		}},
		{"shifted penultimate chunk", 2, []step{
			{13, 0, []int{12, 13}}, {18, 12, []int{12, 18}}, {20, 12, []int{16, 20}},
		}},
		{"restore beyond last full chunk", 1, []step{
			{7, 0, []int{7}}, {10, 7, []int{10}}, {10, 10, []int{10}},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, cold := qwen35PrefixTestDecoder(t, tc.slots), qwen35PrefixTestDecoder(t, 0)
			got, want := make([]float32, d.v), make([]float32, cold.v)
			for _, step := range tc.steps {
				prompt := tokens[:step.length]
				hit, err := d.prefillQwen35(prompt, got, nil, false)
				if err != nil {
					t.Fatal(err)
				}
				var saved []int
				for _, c := range d.qwen35.prefix.entries {
					saved = append(saved, c.position)
				}
				if hit != step.hit || !slices.Equal(saved, step.saved) {
					t.Fatalf("length %d: hit %d, saved %v; want %d, %v", step.length, hit, saved, step.hit, step.saved)
				}
				if err := cold.StepNLastInto(prompt, 0, want); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) {
					t.Fatalf("length %d: prompt logits differ", step.length)
				}
				if err := d.StepInto(3, step.length, got); err != nil {
					t.Fatal(err)
				}
				if err := cold.StepInto(3, step.length, want); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) {
					t.Fatalf("length %d: continuation logits differ", step.length)
				}
			}
		})
	}
}

func TestQwen35FinalScoresReusePrefix(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 2), qwen35PrefixTestDecoder(t, 0)
	prompt := []int{3, 17, 42, 5, 6, 8, 11, 12, 4, 20, 7, 9}
	want, err := cold.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := d.StepNLast(prompt, 0)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("initial scores differ: %v", err)
	}
	calls := 0
	newRecorder := d.ops.newRecorder
	d.ops.newRecorder = func() (recorder, error) {
		calls++
		return newRecorder()
	}
	read := func(tokens []int, pos int) {
		t.Helper()
		if err := cold.StepNLastInto(tokens, pos, want); err != nil {
			t.Fatal(err)
		}
		if err := d.StepNLastInto(tokens, pos, got); err != nil || !slices.Equal(got, want) {
			t.Fatalf("scores at position %d differ: %v", pos, err)
		}
	}
	prompt[10]++
	read(prompt, 0)
	if calls != 3 {
		t.Fatalf("fork used %d recorders, want restore, suffix and checkpoint", calls)
	}
	calls = 0
	read(prompt, 0)
	if calls != 0 {
		t.Fatalf("exact repeat used %d recorders, want none", calls)
	}
	manual, err := d.CheckpointQwen35()
	if err != nil {
		t.Fatal(err)
	}
	if err := d.StepNLastInto(prompt, 0, got[:0]); err == nil || manual.owner != d {
		t.Fatal("invalid destination changed checkpoint state")
	}
	read(prompt, 0)
	if err := d.RestoreQwen35(manual); err == nil {
		t.Fatal("scoring restart preserved a caller's old checkpoint")
	}
	read([]int{5, 12}, len(prompt))
	read(prompt, 0)
	d.SetFastCachedAttention(false)
	if len(d.qwen35.prefix.entries) == 0 {
		t.Fatal("unchanged attention mode lost reusable scores")
	}
	d.SetFastCachedAttention(true)
	cold.SetFastCachedAttention(true)
	if len(d.qwen35.prefix.entries) != 0 {
		t.Fatal("attention mode change preserved old scores")
	}
	read(prompt, 0)
}

func TestQwen35SpeculativeDraftPrefix(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 2), qwen35PrefixTestDecoder(t, 0)
	// The final one-token append uses different paths for scores and state.
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	compareNext := func(pos int) {
		t.Helper()
		got, err := d.Step(17, pos)
		if err != nil {
			t.Fatal(err)
		}
		want, err := cold.Step(17, pos)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("draft continuation differs: %v", err)
		}
	}
	cache := func() {
		t.Helper()
		if err := prefillSpeculativeCache(d, prompt); err != nil {
			t.Fatal(err)
		}
		if err := prefillSpeculativeCache(cold, prompt); err != nil {
			t.Fatal(err)
		}
	}
	cache()
	p := d.qwen35.prefix
	if len(p.entries) != 2 {
		t.Fatalf("draft retained %d checkpoints", len(p.entries))
	}
	tip := p.entries[1]
	if tip.hasLogits || tip.Position() != len(prompt) {
		t.Fatal("draft tip must hold state without scores")
	}
	compareNext(len(prompt))
	cache()
	if p.entries[len(p.entries)-1] != tip {
		t.Fatal("exact draft repeat recomputed the tip")
	}
	compareNext(len(prompt))
	got, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	want, err := cold.StepNLast(prompt, 0)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("scored terminal after draft differs: %v", err)
	}
	n, err := d.prefillQwen35(prompt, nil, nil, true)
	if err != nil || n != 12 {
		t.Fatalf("draft after scored tip reused %d, want 12: %v", n, err)
	}
	if err := cold.prefillCache(prompt); err != nil {
		t.Fatal(err)
	}
	compareNext(len(prompt))
	manual, err := d.CheckpointQwen35()
	if err != nil {
		t.Fatal(err)
	}
	if err := d.prefillCache([]int{-1}); err == nil || manual.owner != d {
		t.Fatal("invalid draft restart changed checkpoint state")
	}
	cache()
	if manual.owner != nil {
		t.Fatal("draft restart retained a caller-owned checkpoint")
	}
	compareNext(len(prompt))
}

// A state-only checkpoint restores the recurrent position but leaves the
// logits from the later step in the output buffer. Position equality alone
// must never let that row escape.
func TestQwen35LiveScoreRewind(t *testing.T) {
	d := qwen35PrefixTestDecoder(t, 2)
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	want, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	saved, err := d.CheckpointQwen35()
	if err != nil {
		t.Fatal(err)
	}
	defer saved.Release()
	later, err := d.Step(9, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(later, want) {
		t.Fatal("fixture did not distinguish continuation scores")
	}
	if err := d.RestoreQwen35(saved); err != nil {
		t.Fatal(err)
	}
	saved.Release()
	calls := 0
	newRecorder := d.ops.newRecorder
	d.ops.newRecorder = func() (recorder, error) { calls++; return newRecorder() }
	for _, expected := range []int{1, 0, 0} {
		calls = 0
		got, err := d.StepNLast(prompt, 0)
		if err != nil || !slices.Equal(got, want) || calls != expected {
			t.Fatalf("replayed wrong scores or used %d recorders, want %d: %v", calls, expected, err)
		}
		clear(got)
	}
}

func TestQwen35LiveScoreContinuation(t *testing.T) {
	d, cold := qwen35PrefixTestDecoder(t, 2), qwen35PrefixTestDecoder(t, 0)
	tokens := []int{3, 17, 42, 5, 6, 8, 11, 12, 4, 20, 7, 9}
	for _, length := range []int{1, 3, 4, 6, 7, 8, 9, 12} {
		prompt := tokens[:length]
		want, err := cold.StepNLast(prompt, 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 3 {
			got, err := d.StepNLast(prompt, 0)
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("length %d call %d: %v", length, i, err)
			}
			clear(got)
		}
		want, err = cold.Step(15, length)
		if err != nil {
			t.Fatal(err)
		}
		got, err := d.Step(15, length)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("continuation at %d: %v", length, err)
		}
	}
}
