//go:build darwin && cgo

package llamagpu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestTinyLlamaAttentionReplay writes one fingerprint per prompt append so two
// binaries can compare every final logit and the ensuing greedy continuation.
func TestTinyLlamaAttentionReplay(t *testing.T) {
	out := os.Getenv("GOAI_ATTENTION_REPLAY_CSV")
	if out == "" {
		t.Skip("set GOAI_ATTENTION_REPLAY_CSV to record trained-model fingerprints")
	}
	raw, err := gguf.OpenRaw(os.Getenv("GOAI_TINYLLAMA_GGUF"))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	tokenizer, err := nlp.UnigramFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	prompts := [][]int{
		tokenizer.Encode("Explain the color of clouds on a clear day. How does light scatter in the sky?"),
		tokenizer.Encode("A loop has four rows, three columns, and two layers. Calculate their product."),
		nil,
	}
	var logits io.Writer
	if path := os.Getenv("GOAI_ATTENTION_REPLAY_LOGITS"); path != "" {
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := f.Close(); err != nil {
				t.Error(err)
			}
		})
		logits = f
	}
	rows := [][]string{{"f16_kv", "prompt", "append_tokens", "prefix_tokens", "logits_per_vector", "prompt_logits_sha256", "decode_logits_sha256", "greedy_ids"}}
	for _, half := range []bool{false, true} {
		t.Run(fmt.Sprintf("f16KV_%t", half), func(t *testing.T) {
			decoder, err := newQuantMetal(model, half)
			if err != nil {
				t.Fatal(err)
			}
			defer decoder.Release()
			decoder.SetFastCachedAttention(os.Getenv("GOAI_BENCH_FAST_CACHED_ATTENTION") == "1")
			for c, prompt := range prompts {
				for _, shape := range [][2]int{{32, 128}, {32, 512}, {32, 1536}, {33, 165}, {64, 512}, {128, 1024}, {256, 1536}} {
					appendCount, prefix := shape[0], shape[1]
					input := make([]int, prefix+appendCount)
					for i := range input {
						if len(prompt) > 0 {
							input[i] = prompt[i%len(prompt)]
						} else {
							input[i] = 1 + i%2000
						}
					}
					if _, err := decoder.StepNLast(input[:prefix], 0); err != nil {
						t.Fatal(err)
					}
					last, err := decoder.StepNLast(input[prefix:], prefix)
					if err != nil {
						t.Fatal(err)
					}
					following, err := decoder.Step(17, len(input))
					if err != nil {
						t.Fatal(err)
					}
					row := []string{strconv.FormatBool(half), strconv.Itoa(c), strconv.Itoa(appendCount), strconv.Itoa(prefix), strconv.Itoa(len(last)), attentionLogitHash(t, last, logits), attentionLogitHash(t, following, logits)}
					ids := make([]string, 32)
					for i := range ids {
						token := slices.Index(last, slices.Max(last))
						ids[i] = strconv.Itoa(token)
						if i+1 < len(ids) {
							last, err = decoder.Step(token, len(input)+i)
							if err != nil {
								t.Fatal(err)
							}
						}
					}
					rows = append(rows, append(row, strings.Join(ids, " ")))
				}
			}
		})
	}
	if t.Failed() {
		return
	}
	f, err := os.Create(out)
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

func attentionLogitHash(t *testing.T, values []float32, logits io.Writer) string {
	t.Helper()
	h := sha256.New()
	for i, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("nonfinite logit at %d", i)
		}
	}
	var dst io.Writer = h
	if logits != nil {
		dst = io.MultiWriter(h, logits)
	}
	if err := binary.Write(dst, binary.LittleEndian, values); err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}
