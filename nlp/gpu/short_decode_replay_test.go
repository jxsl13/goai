//go:build darwin && cgo

package gpu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestTinyLlamaShortDecodeReplay fingerprints every logit through the first
// 130 single-token steps, crossing the boundary with the long-cache kernel.
func TestTinyLlamaShortDecodeReplay(t *testing.T) {
	path := os.Getenv("GOAI_SHORT_DECODE_REPLAY_CSV")
	if testing.Short() || path == "" {
		t.Skip("set GOAI_SHORT_DECODE_REPLAY_CSV for a trained replay")
	}
	raw, model := shortDecodeModel(t)
	tok, err := nlp.UnigramFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	prompts := [][]int{{1}, tok.Encode("What makes the sky blue during the day?"), tok.Encode("Calculate the product of three, four and five.")}
	rows := [][]string{{"f16_kv", "prompt", "steps", "logits_per_step", "logits_sha256", "top_token_ids"}}
	for _, half := range []bool{false, true} {
		t.Run(strconv.FormatBool(half), func(t *testing.T) {
			dec, err := newQuantMetal(model, half)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Release()
			for i, prompt := range prompts {
				h := sha256.New()
				ids := make([]string, 130)
				token := 1
				for pos := range ids {
					if pos < len(prompt) {
						token = prompt[pos]
					}
					logits, err := dec.Step(token, pos)
					if err != nil {
						t.Fatal(err)
					}
					for _, x := range logits {
						if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
							t.Fatalf("nonfinite logit at step %d", pos)
						}
					}
					if err := binary.Write(h, binary.LittleEndian, logits); err != nil {
						t.Fatal(err)
					}
					token = slices.Index(logits, slices.Max(logits))
					ids[pos] = strconv.Itoa(token)
				}
				rows = append(rows, []string{strconv.FormatBool(half), strconv.Itoa(i), strconv.Itoa(len(ids)), strconv.Itoa(model.Config.Vocab), fmt.Sprintf("%x", h.Sum(nil)), strings.Join(ids, " ")})
			}
		})
	}
	if t.Failed() {
		return
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := csv.NewWriter(f).WriteAll(rows)
	closeErr := f.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
}

// shortDecodeModel opens the trained GGUF selected for an explicit benchmark.
func shortDecodeModel(t testing.TB) (*gguf.RawFileHandle, *nlp.QuantLlama) {
	t.Helper()
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if path == "" {
		t.Skip("set GOAI_TINYLLAMA_GGUF to the trained model")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { model.Close() })
	return raw, model
}

func TestTinyLlamaCacheOnlyPrefillMatchesAppend(t *testing.T) {
	_, model := shortDecodeModel(t)
	dec, err := NewQuantF16KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	prefix := make([]int, 257)
	for i := range prefix {
		prefix[i] = 1 + i*137%12000
	}
	suffix := []int{40, 82, 124, 166}
	if _, err := dec.StepNLast(prefix, 0); err != nil {
		t.Fatal(err)
	}
	want, err := dec.StepN(suffix, len(prefix))
	if err != nil {
		t.Fatal(err)
	}
	cached, err := NewQuantF16KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer cached.Release()
	if err := cached.prefillCache(prefix); err != nil {
		t.Fatal(err)
	}
	got, err := cached.StepN(suffix, len(prefix))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("append logits differ after cache-only prefill")
	}
}

// BenchmarkTinyLlamaShortDecode times 64 synchronized single-token steps
// starting at position zero, with the selected cache storage precision.
func BenchmarkTinyLlamaShortDecode(b *testing.B) {
	_, model := shortDecodeModel(b)
	for _, half := range []bool{false, true} {
		name := "f32"
		if half {
			name = "f16"
		}
		b.Run(name, func(b *testing.B) {
			d, err := newQuantMetal(model, half)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			run := func() {
				for pos := range 64 {
					if err := d.stepInto(pos+1, pos); err != nil {
						b.Fatal(err)
					}
				}
			}
			run()
			for b.Loop() {
				run()
			}
			b.ReportMetric(64*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}
