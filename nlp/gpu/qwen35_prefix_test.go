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
	if _, err := d.prefillQwen35(prompt[:6], nil); err != nil {
		t.Fatal(err)
	}
	// The cold schedule for six tokens is 3+3, while for eight it is 4+4.
	got := make([]float32, d.Vocab())
	reused, err := d.prefillQwen35(prompt, got)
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
