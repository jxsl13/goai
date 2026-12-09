//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

const glModelPath = "../../models/tinyllama-1.1b-chat-q8_0.gguf"

func TestDownloadLastLogitRow(t *testing.T) {
	if !Available() {
		t.Skip("cuda: no CUDA-capable device")
	}
	const vocab = 5
	last := []float32{-3.5, math.Float32frombits(0x80000000), 0.125, math.Float32frombits(0x7fc01234), 9}
	for _, rows := range []int{1, 3} {
		matrix := make([]float32, rows*vocab)
		for i := range matrix {
			matrix[i] = float32(i + 100)
		}
		copy(matrix[(rows-1)*vocab:], last)
		d, err := NewDeviceF32(rows, vocab)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Free)
		if err := d.UploadF32(matrix); err != nil {
			t.Fatal(err)
		}
		got, err := downloadLastLogitRow(d)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != vocab {
			t.Fatalf("rows=%d: got %d logits, want %d", rows, len(got), vocab)
		}
		for i, want := range last {
			if math.Float32bits(got[i]) != math.Float32bits(want) {
				t.Fatalf("rows=%d column=%d: got bits %08x, want %08x", rows, i, math.Float32bits(got[i]), math.Float32bits(want))
			}
		}
	}
}

// generateEager decodes greedily using stepEager for EVERY token (no graph) — the reference the
// graph path must reproduce exactly.
func (gd *llamaGraph) generateEager(prompt []int, maxNew int) ([]int, error) {
	out := append([]int(nil), prompt...)
	// Share the SAME batched prefill as Generate so the graph-vs-eager oracle isolates the DECODE
	// mechanism (graph replay vs eager launches) — identical prefill (incl. its f16-accum WMMA).
	logits, err := gd.Prefill(prompt)
	if err != nil {
		return nil, err
	}
	pos := len(prompt)
	for range maxNew {
		if pos >= gd.maxLen {
			break
		}
		next := glTestArgmax(logits)
		out = append(out, next)
		l, err := gd.stepEager(next, pos)
		if err != nil {
			return nil, err
		}
		logits = l
		pos++
	}
	return out, nil
}

// TestGraphLlamaDecodeMatchesEager proves the CUDA-graph decode path reproduces pure-eager execution
// token-for-token: both run the identical forwardBody op chain, so graph replay (capture-once +
// pos.Set/emb/Launch per token) must equal eager launches. A divergence means the graph capture or
// the device-pos buffer update is wrong. Dims are multiples of 256 (Q4_K super-block).
func TestGraphLlamaDecodeMatchesEager(t *testing.T) {
	if !Available() {
		t.Skip("cuda: no CUDA-capable device")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 256, Ctx: 128, Dim: 256, Heads: 8, KVHeads: 2, Layers: 4,
		Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}
	m, err := nlp.NewLlama(cfg, 5)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{1, 9, 42, 17}
	const maxNew = 24

	// eager reference
	gdE, err := newTestQ4KLlamaGraph(m, cfg.Ctx)
	if err != nil {
		t.Fatal(err)
	}
	eager, err := gdE.generateEager(prompt, maxNew)
	gdE.Release()
	if err != nil {
		t.Fatal(err)
	}

	// Compare eager launches against the captured decode graph.
	gdG, err := gpu.NewLlamaQ4KGraphCUDA(m, cfg.Ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer gdG.Release()
	graph, err := gdG.GenerateGreedy(prompt, maxNew)
	if err != nil {
		t.Fatal(err)
	}

	if len(graph) != len(eager) {
		t.Fatalf("length mismatch: graph %d, eager %d", len(graph), len(eager))
	}
	for i := range graph {
		if graph[i] != eager[i] {
			t.Fatalf("token %d: graph=%d eager=%d (graph decode diverges from eager)", i, graph[i], eager[i])
		}
	}
	t.Logf("llamaGraph: graph decode == eager decode over %d tokens (capture/replay correct)", len(graph))
}

// BenchmarkGraphLlamaPrefill times the graph decoder's batched Prefill on real TinyLlama — the
// path the wo/wd WMMA routing speeds up (~3× over the prior scalar-MT o/down projections).
func benchGraphPrefill(b *testing.B, seq int) {
	if !Available() {
		b.Skip("cuda: no CUDA-capable device")
	}
	if _, err := os.Stat(glModelPath); err != nil {
		b.Skipf("model not present (%s)", glModelPath)
	}
	f, err := gguf.ReadFile(glModelPath)
	if err != nil {
		b.Fatal(err)
	}
	model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
	if err != nil {
		b.Fatal(err)
	}
	gd, err := newTestQ4KLlamaGraph(model, seq+8)
	if err != nil {
		b.Fatal(err)
	}
	defer gd.Release()
	prompt := make([]int, seq)
	for i := range prompt {
		prompt[i] = (i*7 + 1) % model.Config.Vocab
	}
	if _, err := gd.Prefill(prompt); err != nil { // prime
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := gd.Prefill(prompt); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	b.ReportMetric(float64(seq)*float64(b.N)/b.Elapsed().Seconds(), "tok/s")
}

func BenchmarkGraphLlamaPrefill512(b *testing.B) { benchGraphPrefill(b, 512) }
func BenchmarkGraphLlamaPrefill128(b *testing.B) { benchGraphPrefill(b, 128) }

func glTestArgmax(v []float32) int {
	best, bi := v[0], 0
	for i, x := range v {
		if x > best {
			best, bi = x, i
		}
	}
	return bi
}

// TestGraphLlamaDecodePureSpeed times ONLY the captured-graph decode replays on real TinyLlama (prefill
// + capture excluded), the apples-to-apples match for llama.cpp llama-bench tg (Vulkan Q8 = 244 tok/s).
// This is the production form of the q4kGraphDecoder POC (#885, 253.5 tok/s).
func TestGraphLlamaDecodePureSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("model-loading integration test")
	}
	if !Available() {
		t.Skip("cuda: no CUDA-capable device")
	}
	if _, err := os.Stat(glModelPath); err != nil {
		t.Skipf("model not present (%s)", glModelPath)
	}
	f, err := gguf.ReadFile(glModelPath)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	const prefill, steps = 8, 64
	gd, err := newTestQ4KLlamaGraph(model, prefill+steps+4)
	if err != nil {
		t.Fatal(err)
	}
	defer gd.Release()
	for i := 0; i < prefill; i++ {
		if _, err := gd.stepEager((i*131+1)%model.Config.Vocab, i); err != nil {
			t.Fatal(err)
		}
	}
	if err := gd.Capture(); err != nil {
		t.Fatal(err)
	}
	// warm the graph once, then time pure decode replays with GPU argmax (1-int transfer/token).
	tk := 1
	if err := gd.pos.Set(prefill); err != nil {
		t.Fatal(err)
	}
	if err := gd.emb.EmbedInto([]int32{int32(tk)}, gd.dx); err != nil {
		t.Fatal(err)
	}
	must0(t, gd.graph.Launch())
	must0(t, GraphSync())
	t0 := time.Now()
	for d := 0; d < steps; d++ {
		tk = gd.logits.Argmax()
		must0(t, gd.pos.Set(prefill+1+d))
		must0(t, gd.emb.EmbedInto([]int32{int32(tk)}, gd.dx))
		must0(t, gd.graph.Launch())
		must0(t, GraphSync())
	}
	tps := float64(steps) / time.Since(t0).Seconds()
	t.Logf("production llamaGraph pure graph decode: %.1f tok/s (POC 253.5; llama.cpp Vulkan Q8 244)", tps)
	if tps < 200 {
		t.Fatalf("graph decode slower than expected: %.1f tok/s", tps)
	}
}

func must0(t *testing.T, err error) {
	if err != nil {
		t.Helper()
		t.Fatal(err)
	}
}

// TestGraphLlamaBatchedPrefillSpeed times batched prefill vs the naive per-token eager prefill for a
// realistic prompt length on real TinyLlama — the batched pass reads each weight ONCE across M rows
// (WMMA tensor-core GEMM at M>=48) instead of M weight-bandwidth-bound M=1 GEMVs.
func TestGraphLlamaBatchedPrefillSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("model-loading integration test")
	}
	if !Available() {
		t.Skip("cuda: no CUDA-capable device")
	}
	if _, err := os.Stat(glModelPath); err != nil {
		t.Skipf("model not present (%s)", glModelPath)
	}
	f, err := gguf.ReadFile(glModelPath)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	const M = 128
	prompt := make([]int, M)
	for i := range prompt {
		prompt[i] = (i*131 + 1) % model.Config.Vocab
	}
	// batched
	gdB, err := newTestQ4KLlamaGraph(model, M+8)
	if err != nil {
		t.Fatal(err)
	}
	must0(t, func() error { _, e := gdB.Prefill(prompt); return e }())
	must0(t, GraphSync())
	t0 := time.Now()
	_, err = gdB.Prefill(prompt)
	must0(t, err)
	must0(t, GraphSync())
	batched := time.Since(t0)
	gdB.Release()
	// eager per-token
	gdE, err := newTestQ4KLlamaGraph(model, M+8)
	if err != nil {
		t.Fatal(err)
	}
	defer gdE.Release()
	for i, tok := range prompt {
		if _, err := gdE.stepEager(tok, i); err != nil {
			t.Fatal(err)
		}
	}
	must0(t, GraphSync())
	t1 := time.Now()
	for i, tok := range prompt {
		if _, err := gdE.stepEager(tok, i); err != nil {
			t.Fatal(err)
		}
	}
	must0(t, GraphSync())
	eager := time.Since(t1)
	t.Logf("prefill M=%d: batched %v vs eager-per-token %v (%.2fx)", M, batched, eager, float64(eager)/float64(batched))
}

func testLlamaWeights(m *nlp.Llama) gpudecode.LlamaWeights {
	c := m.Config
	weights := gpudecode.LlamaWeights{
		Vocab: c.Vocab, Ctx: c.Ctx, Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, Hidden: c.Hidden,
		Eps: c.Eps, RopeBase: c.RopeBase, TokEmb: m.TokEmb, Norm: m.Norm.Gamma, Out: m.Out,
		Blocks: make([]gpudecode.LlamaBlockWeights, len(m.Blocks)),
	}
	for i, b := range m.Blocks {
		weights.Blocks[i] = gpudecode.LlamaBlockWeights{
			AttnNorm: b.AttnNorm.Gamma, FFNNorm: b.FFNNorm.Gamma,
			Wq: b.Wq, Wk: b.Wk, Wv: b.Wv, Wo: b.Wo,
			Gate: b.FFN.Wgate, Up: b.FFN.Wup, Down: b.FFN.Wdown,
		}
	}
	return weights
}

func newTestQ4KLlamaGraph(m *nlp.Llama, maxLen int) (*llamaGraph, error) {
	return newLlamaQ4KGraph(testLlamaWeights(m), maxLen, false)
}
