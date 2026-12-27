//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// TestMetalPagedKVQuality compares the next-token distributions of quantized
// paged KV with binary16 over teacher-forced source code and prose. Set
// GOAI_TEST_KV_QUALITY_GGUF to a checkpoint and, optionally,
// GOAI_TEST_KV_QUALITY_CONTEXT to the prompt tokens (default 6000).
func TestMetalPagedKVQuality(t *testing.T) {
	path := os.Getenv("GOAI_TEST_KV_QUALITY_GGUF")
	if testing.Short() || path == "" {
		t.Skip("set GOAI_TEST_KV_QUALITY_GGUF to compare KV storage")
	}
	context := 6000
	if v := os.Getenv("GOAI_TEST_KV_QUALITY_CONTEXT"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 2 {
			t.Fatalf("invalid context %q", v)
		}
		context = n
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	var encode func(string) []int
	if raw.Metadata["tokenizer.ggml.model"] == "llama" {
		tokenizer, err := nlp.SPMFromGGUF(raw.Metadata)
		if err != nil {
			t.Fatal(err)
		}
		encode = func(s string) []int { return tokenizer.Encode(s) }
	} else {
		tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
		if err != nil {
			t.Fatal(err)
		}
		encode = func(s string) []int { return tokenizer.Encode(s) }
	}
	const samples = 256
	for _, text := range []struct {
		name  string
		files []string
	}{
		{"code", []string{"batch_scheduler.go", "metal_batched.go", "decoder.go"}},
		{"prose", []string{"../../docs/perf-notes-mla.md", "../../docs/perf-notes-serving.md"}},
	} {
		var source strings.Builder
		for _, file := range text.files {
			data, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			source.Write(data)
		}
		tokens := encode(source.String())
		if len(tokens) < context+samples {
			t.Fatalf("%s has %d tokens, want %d", text.name, len(tokens), context+samples)
		}
		trace := func(options ...MetalBatchOption) [][]float32 {
			t.Helper()
			limit := context + samples + metalKVPageTokens
			dec, err := NewBatchedMetalFromGGUF(raw, 1, limit, append(options, WithMetalKVPoolTokens(limit))...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			seq := []gpudecode.BatchSequence{dec.NewSequence()}
			prompt := make([]int32, context-1)
			for i := range prompt {
				prompt[i] = int32(tokens[i])
			}
			prefillChunks(t, dec, seq, [][]int32{prompt}, 512)
			rows := make([][]float32, samples)
			for i := range rows {
				rows[i] = batchLogits(t, dec, seq, []int32{int32(tokens[context+i-1])})
			}
			return rows
		}
		reference := trace()
		for _, storage := range []struct {
			name   string
			option MetalBatchOption
		}{{"q8", WithMetalKVQ8()}, {"q8q4", WithMetalKVQ8Q4()}} {
			var loss, kl float64
			same := 0
			for i, candidate := range trace(storage.option) {
				r := reference[i]
				rz, cz := qwenTestLogSumExp(r), qwenTestLogSumExp(candidate)
				target := tokens[context+i]
				loss += (cz - float64(candidate[target])) - (rz - float64(r[target]))
				for j, v := range r {
					a, b := float64(v)-rz, float64(candidate[j])-cz
					kl += math.Exp(a) * (a - b)
				}
				if sampling.Argmax(r) == sampling.Argmax(candidate) {
					same++
				}
			}
			change := math.Exp(loss/samples) - 1
			t.Logf("%s %s: perplexity %+.2f%%, mean KL %.5f nats, same best token %d of %d", text.name, storage.name, 100*change, kl/samples, same, samples)
			if !(math.Abs(change) <= .02 && kl/samples <= .01) {
				t.Errorf("%s with %s KV exceeds 2%% perplexity change or 0.01 nats mean KL", text.name, storage.name)
			}
		}
	}
}
