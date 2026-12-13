//go:build darwin && cgo

package gpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type declaringStopSampler struct {
	nlp.TokenSampler
	id int
}

func (s declaringStopSampler) StopTokens() []int { return []int{s.id} }

func TestMetalGenerationEOSMatchesCPU(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	previous := backend.Preference()
	backend.SetPreference(backend.CPU)
	defer backend.SetPreference(previous...)
	for _, name := range []string{"Llama", "Qwen3.5"} {
		t.Run(name, func(t *testing.T) {
			var device *Decoder
			var cpu func([]int, int, nlp.TokenSampler, ...nlp.GenerateOption) ([]int, error)
			var err error
			switch name {
			case "Llama":
				raw := mappedLlamaFixture(t)
				m, e := nlp.QuantDenseFromMappedGGUF(raw)
				if e != nil {
					t.Fatal(e)
				}
				defer m.Close()
				cpu = m.Generate
				device, err = NewQuantMetalFromGGUF(raw, 32)
			case "Qwen3.5":
				raw, e := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
				if e != nil {
					t.Fatal(e)
				}
				defer raw.Close()
				m, e := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
				if e != nil {
					t.Fatal(e)
				}
				defer m.Close()
				cpu = m.Generate
				device, err = NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefixCache(2))
			}
			if err != nil {
				t.Fatal(err)
			}
			defer device.Release()
			prompt := []int{3, 17, 42, 5, 63, 0, 29}
			reference, err := cpu(prompt, 8, nlp.Greedy())
			if err != nil {
				t.Fatal(err)
			}
			stopAt := 1
			for i, token := range reference[len(prompt)+1:] {
				if token != reference[len(prompt)] {
					stopAt = i + 2
					break
				}
			}
			stopID := reference[len(prompt)+stopAt-1]
			want, err := cpu(prompt, 16, nlp.Greedy(), nlp.WithEOS(stopID))
			if err != nil || len(want) != len(prompt)+stopAt {
				t.Fatalf("CPU stop %d produced %v, %v", stopID, want, err)
			}
			for _, declared := range []bool{false, true} {
				var sampler nlp.TokenSampler = nlp.Greedy()
				eos := nlp.WithEOS(-1, stopID)
				if declared {
					sampler = declaringStopSampler{TokenSampler: sampler, id: stopID}
					eos = nlp.WithEOS()
				}
				var seen []int
				got, err := device.Generate(prompt, 16, sampler, eos, nlp.WithTokenCallback(func(token int) bool {
					seen = append(seen, token)
					return false
				}))
				if err != nil || !slices.Equal(got, want) || !slices.Equal(seen, want[len(prompt):]) {
					t.Fatalf("declared=%t: got %v, streamed %v, error %v; want %v", declared, got, seen, err, want)
				}
				if device.qwen35 != nil && device.qwen35.nextPos != len(want)-1 {
					t.Fatalf("GPU fed the EOS back at position %d", device.qwen35.nextPos)
				}
			}
		})
	}
}

func TestMetalBatchGenerationStopsOneSequence(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := mappedLlamaFixture(t)
	batch, err := NewBatchedQuantMetalFromGGUF(raw, 2, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	serial, err := NewQuantMetalFromGGUF(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer serial.Release()
	prompts := [][]int{{7}, {3, 21, 5, 66, 23}}
	wants := make([][]int, 2)
	for i, prompt := range prompts {
		count := []int{1, 5}[i]
		wants[i], err = serial.Generate(prompt, count, nlp.Greedy())
		if err != nil {
			t.Fatal(err)
		}
	}
	streamed := make([][]int, 2)
	requests := []BatchRequest{
		{Prompt: prompts[0], MaxNew: 7, Options: []nlp.GenerateOption{
			nlp.WithEOS(wants[0][len(prompts[0])]),
			nlp.WithTokenCallback(func(token int) bool { streamed[0] = append(streamed[0], token); return false }),
		}},
		{Prompt: prompts[1], MaxNew: 7, Sampler: declaringStopSampler{TokenSampler: nlp.Greedy(), id: -1}, Options: []nlp.GenerateOption{
			nlp.WithTokenCallback(func(token int) bool { streamed[1] = append(streamed[1], token); return len(streamed[1]) == 5 }),
		}},
	}
	for _, arm := range []struct {
		name string
		dec  gpudecode.BatchedLlama
	}{
		{"decode only", decodeOnlyBatch{batch}},
		{"prefill", batch},
	} {
		t.Run(arm.name, func(t *testing.T) {
			clear(streamed)
			got, err := GenerateBatch(arm.dec, requests)
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range wants {
				if !slices.Equal(got[i], want) || !slices.Equal(streamed[i], want[len(prompts[i]):]) {
					t.Fatalf("row %d: generated %v and streamed %v, want %v", i, got[i], streamed[i], want)
				}
			}
		})
	}
	for range requests {
		s := batch.NewSequence()
		if s == nil {
			t.Fatal("request did not release its slot")
		}
		defer s.Release()
	}
}
