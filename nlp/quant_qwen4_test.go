package nlp

import (
	"errors"
	"io"
	"math"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func openQwen4Fixture(t *testing.T) (*gguf.RawFileHandle, *QuantQwen4) {
	t.Helper()
	raw, err := gguf.OpenRawModel(testutil.WriteQwen4GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	m, err := QuantQwen4FromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return raw, m
}

func qwen4TestPrompt() []int {
	prompt := make([]int, 90)
	for i := range prompt {
		prompt[i] = (i*i*7 + 3*i + 5) % 64
	}
	return prompt
}

// Greedy output of llama-server b13171 on the same file and prompt, and its
// log probabilities for the last token. The prompt has 22 complete blocks, of
// which the attention layer may read four.
var (
	qwen4LlamaTokens   = []int{31, 9, 9, 9, 9, 38, 49, 33, 58, 2, 9, 15}
	qwen4LlamaLogProbs = []float64{
		-4.1154, -3.4734, -5.6331, -5.1472, -3.6764, -4.3113, -4.6429, -4.5557,
		-3.7395, -4.0641, -4.9844, -4.2199, -3.4508, -5.1571, -4.4430, -3.0700,
		-3.8544, -4.6836, -4.5917, -4.0976, -4.4402, -4.8479, -4.6102, -3.4578,
		-4.3120, -5.0077, -4.2676, -3.8546, -5.2607, -5.1650, -3.3282, -3.7655,
		-5.0205, -5.1321, -3.6276, -4.5103, -5.3030, -4.5416, -3.4799, -4.8513,
		-4.8669, -3.2090, -3.6730, -5.2630, -4.4542, -4.3770, -4.2344, -4.3742,
		-4.2781, -3.2344, -4.9153, -5.3698, -3.6985, -3.8514, -5.1755, -4.8297,
		-3.7350, -3.4439, -4.9788, -5.2324, -3.8970, -4.9956, -5.3688, -3.7370,
	}
)

func TestQuantQwen4MatchesLlamaCpp(t *testing.T) {
	_, m := openQwen4Fixture(t)
	prompt := qwen4TestPrompt()
	got, err := m.Generate(prompt, len(qwen4LlamaTokens), Greedy())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got[len(prompt):], qwen4LlamaTokens) {
		t.Fatalf("generated %v, llama.cpp %v", got[len(prompt):], qwen4LlamaTokens)
	}
	ctx, st := NewQuantProjectionContext(m.Out), m.NewDecodeState()
	logits, err := m.decodeRows(ctx, st, got[:len(got)-1], true, nil)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v))
	}
	for id, want := range qwen4LlamaLogProbs {
		if p := float64(logits[id]) - math.Log(sum); math.Abs(p-want) > 0.01 {
			t.Errorf("token %d: log probability %.4f, llama.cpp %.4f", id, p, want)
		}
	}
}

// Blocks, n-gram windows, and the convolution all span chunk boundaries.
func TestQuantQwen4ChunksMatchSteps(t *testing.T) {
	_, m := openQwen4Fixture(t)
	prompt := qwen4TestPrompt()
	ctx := NewQuantProjectionContext(m.Out)
	steps := m.NewDecodeState()
	var want []float32
	for _, token := range prompt {
		var err error
		if want, err = m.DecodeStep(ctx, steps, token); err != nil {
			t.Fatal(err)
		}
	}
	for _, size := range []int{1, 3, 4, 7, 32, 90} {
		st := m.NewDecodeState()
		var got []float32
		for chunk := range slices.Chunk(prompt, size) {
			var err error
			// Rows without logits skip the end of the last layer.
			if got, err = m.decodeRows(ctx, st, chunk, st.Len()+len(chunk) == len(prompt), nil); err != nil {
				t.Fatal(err)
			}
		}
		if st.Len() != len(prompt) {
			t.Errorf("chunks of %d: state has %d tokens", size, st.Len())
		}
		for i := range got {
			if math.Abs(float64(got[i]-want[i])) > 1e-3 {
				t.Fatalf("chunks of %d: logit %d is %v, single steps give %v", size, i, got[i], want[i])
			}
		}
		// Reads can be shorter than a tick of the Windows clock.
		if reads := st.RowReads(); reads.Rows == 0 || reads.Rows > m.NGrams.Heads()*len(prompt) || reads.Time <= 0 && runtime.GOOS != "windows" {
			t.Errorf("chunks of %d: row reads %+v", size, reads)
		}
	}
}

func TestQwen4LookupTokens(t *testing.T) {
	raw, m := openQwen4Fixture(t)
	tokens := []int32{4, 9, 4, 9, 4, 63, 9, 4, 9, 1}
	history := []int32{8, 4, 9}
	want := make([]float32, 0, len(tokens)*m.NGrams.Width())
	row := make([]float32, m.NGrams.Width())
	for i, token := range tokens {
		if err := m.NGrams.Lookup(row, token, slices.Concat(history, tokens[:i])); err != nil {
			t.Fatal(err)
		}
		want = append(want, row...)
	}
	table := raw.Tensors[qwen4NGramTable].Data
	for name, src := range map[string]io.ReaderAt{"mapping": nil, "file": m.rows, "reader": strings.NewReader(string(table))} {
		got := make([]float32, len(want))
		n, err := m.NGrams.LookupTokens(got, tokens, history, src)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: rows differ from Lookup", name)
		}
		// The first five tokens repeat two contexts, so they share rows.
		if n >= m.NGrams.Heads()*len(tokens)-4 {
			t.Errorf("%s: read %d rows for %d tokens", name, n, len(tokens))
		}
	}
	if _, err := m.NGrams.LookupTokens(want, tokens, history, strings.NewReader("")); !errors.Is(err, io.EOF) {
		t.Errorf("short table: %v", err)
	}
	if _, err := m.NGrams.LookupTokens(want[1:], tokens, history, nil); err == nil {
		t.Error("accepted a short destination")
	}
	if _, err := m.NGrams.LookupTokens(row, []int32{-1}, nil, nil); err == nil {
		t.Error("accepted a negative token")
	}
}

func TestQuantQwen4RejectsBadGGUF(t *testing.T) {
	raw, _ := openQwen4Fixture(t)
	for name, tc := range map[string]struct {
		key   string
		value any
		want  string
	}{
		"architecture":  {"general.architecture", "qwen35", "want qwen4exp"},
		"streams":       {"qwen4exp.hyper_connection.count", uint32(0), "positive count"},
		"ratios":        {"qwen4exp.attention.compress_ratios", []any{uint32(4)}, "entries for 4 layers"},
		"block":         {"qwen4exp.attention.compress_ratios", []any{uint32(0), uint32(0), uint32(0), uint32(1)}, "block size"},
		"budget":        {"qwen4exp.attention.indexer.top_k", uint32(15), "blocks of 4"},
		"n-gram layers": {"qwen4exp.ple.layers", []any{uint32(0), uint32(1)}, "only one"},
		"n-gram layer":  {"qwen4exp.ple.layers", []any{uint32(4)}, "outside 4 layers"},
	} {
		old := raw.Metadata[tc.key]
		raw.Metadata[tc.key] = tc.value
		if m, err := QuantQwen4FromGGUF(raw); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
			if m != nil {
				_ = m.Close()
			}
		}
		raw.Metadata[tc.key] = old
	}
	weight := raw.Tensors["blk.3.indexer.k_norm.weight"]
	delete(raw.Tensors, "blk.3.indexer.k_norm.weight")
	if _, err := QuantQwen4FromGGUF(raw); err == nil || !strings.Contains(err.Error(), "indexer.k_norm") {
		t.Errorf("missing tensor: %v", err)
	}
	raw.Tensors["blk.3.indexer.k_norm.weight"] = weight
}
