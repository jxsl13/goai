package nlp

import (
	"math"
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/tensor"
)

func TestNemotronGroupedMixerNorm(t *testing.T) {
	b := QuantMamba2Mixer{Intermediate: 4, normGroups: 2, Eps: 1e-5,
		NormW: tensor.WrapFloat32(tensor.Shape{4}, []float32{1, 2, -1, 3})}
	y, z := []float64{2, 4, 30, -10}, []float64{1, 1, 1, 1}
	x := make([]float32, len(y))
	b.gatedRMSNorm(x, y, z, make([]float64, 4), make([]float64, 4))
	activation := 1 / (1 + math.Exp(-1.0))
	for i, gain := range []float64{1, 2, -1, 3} {
		a, v := y[i/2*2]*activation, y[i/2*2+1]*activation
		want := gain * y[i] * activation / math.Sqrt((a*a+v*v)/2+b.Eps)
		if delta := math.Abs(float64(x[i]) - want); !(delta < 1e-6) {
			t.Fatalf("grouped feature %d is %g, want %g", i, x[i], want)
		}
	}
}

func TestNemotronHybridGGUF(t *testing.T) {
	raw := testutil.NemotronHFixture(t)
	model, err := loadQuantNemotronH(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if model.layers[0].mixer.normGroups != 2 || model.layers[1].attention == nil || model.layers[2].moe == nil {
		t.Fatal("the model did not dispatch all three hybrid blocks")
	}
	state := model.newState()
	ctx := NewQuantProjectionContext(model.head)
	for i, tok := range []int{1, 3, 8, 7} {
		logits, err := model.decode(ctx, state, tok, i == 3)
		if err != nil {
			t.Fatal(err)
		}
		if i == 3 {
			for j, v := range rowLogits(logits) {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("nonfinite logit %d: %g", j, v)
				}
			}
		}
	}
	if state.kv.K[1].Shape()[0] != 4 || state.kv.K[0] != nil || state.kv.K[2] != nil {
		t.Fatal("KV cache was not restricted to the attention layer")
	}
	if !slices.ContainsFunc(state.mix[0].H, func(x float64) bool { return x != 0 }) {
		t.Fatal("recurrent state did not advance")
	}
	prompt := []int{1, 3, 8, 7}
	one, err := model.Generate(prompt, 3, Greedy())
	if err != nil {
		t.Fatal(err)
	}
	two, err := model.Generate(prompt, 3, Greedy())
	if err != nil || len(one) != 7 || !slices.Equal(one, two) {
		t.Fatalf("hybrid generation was not repeatable: %v %v %v", one, two, err)
	}
}

func TestDenseNemotronHDispatch(t *testing.T) {
	raw := testutil.DenseNemotronHFixture(t)
	model, err := QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	m, ok := model.(*quantNemotronH)
	if !ok || len(m.layers) != 3 {
		t.Fatalf("unexpected dense decoder %T", model)
	}
	a := m.layers[1].attention
	if m.layers[0].mixer == nil || a == nil || a.packed != nil || a.qkv.Wq == nil || m.layers[2].ffn == nil || m.layers[2].moe != nil {
		t.Fatal("missing recurrent, separate attention or dense FFN layer")
	}
	prompt := []int{1, 3, 7, 5}
	out, err := model.Generate(prompt, 3, Greedy())
	if err != nil || len(out) != len(prompt)+3 || !slices.Equal(out[:len(prompt)], prompt) {
		t.Fatalf("dense generation: %v, %v", out, err)
	}
}

func TestDenseNemotronHRejectsMalformedLayers(t *testing.T) {
	for _, name := range []string{"wrong prefix", "truncated layer list", "missing key", "missing dense projection"} {
		t.Run(name, func(t *testing.T) {
			raw := testutil.DenseNemotronHFixture(t)
			switch name {
			case "wrong prefix":
				raw.Metadata[ggufArch] = "nemotron_h_moe"
			case "truncated layer list":
				raw.Metadata["nemotron_h.feed_forward_length"] = []any{uint32(0)}
			case "missing key":
				delete(raw.Tensors, "blk.1.attn_k.weight")
			case "missing dense projection":
				delete(raw.Tensors, "blk.2.ffn_up.weight")
			}
			if model, err := QuantModelFromGGUF(raw); err == nil {
				model.Close()
				t.Fatal("accepted malformed checkpoint")
			}
		})
	}
}

func TestNemotronHChunkedCPU(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, raw := range []*gguf.RawFileHandle{testutil.DenseNemotronHFixture(t), testutil.NemotronHFixture(t)} {
		arch := raw.Metadata[ggufArch].(string)
		raw.Metadata[arch+".context_length"] = uint32(544)
		t.Run(arch, func(t *testing.T) {
			m, err := loadQuantNemotronH(raw)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			ends := []int{1, 3, 7, 263, 266, 267}
			if arch == "nemotron_h_moe" {
				ends = []int{1, 3, 7, 519, 522, 523}
			}
			tokens := make([]int, ends[len(ends)-1])
			for i := range tokens {
				tokens[i] = (7*i + 11) % 32
			}
			serial, batch := m.newState(), m.newState()
			start := 0
			for _, end := range ends {
				part := tokens[start:end]
				got, err := m.run(ctx, batch, part, len(part))
				if err != nil {
					t.Fatal(err)
				}
				for i, id := range part {
					want, err := m.decode(ctx, serial, id, true)
					if err != nil {
						t.Fatal(err)
					}
					for j, v := range rowLogits(want) {
						if delta := math.Abs(got.AtF64(i, j) - v); !(delta <= 1e-5*max(1, math.Abs(v))) {
							t.Fatalf("row %d logit %d: %g vs %g", start+i, j, got.AtF64(i, j), v)
						}
					}
				}
				// A matrix projection and a sequence of vector products can
				// round differently even on the first convolution input.
				check := func(name string, a, b []float64) {
					t.Helper()
					if len(a) != len(b) {
						t.Fatalf("%s length %d vs %d", name, len(a), len(b))
					}
					for j, x := range a {
						if !(math.Abs(x-b[j]) <= 1e-5*max(1, math.Abs(b[j]))) {
							t.Fatalf("%s after %d rows at %d: %g vs %g", name, end, j, x, b[j])
						}
					}
				}
				check("history", batch.mix[0].ConvBuf, serial.mix[0].ConvBuf)
				check("state", batch.mix[0].H, serial.mix[0].H)
				for _, kv := range [][2]*tensor.Tensor{{batch.kv.K[1], serial.kv.K[1]}, {batch.kv.V[1], serial.kv.V[1]}} {
					a, b := rows2D(kv[0]), rows2D(kv[1])
					if len(a) != end || len(b) != end {
						t.Fatalf("KV length after %d rows", end)
					}
					for j := range a {
						check("KV", a[j], b[j])
					}
				}
				start = end
			}
			prompt := append(slices.Clone(tokens), 1)
			want := slices.Clone(prompt)
			for range 4 {
				logits, err := m.decode(ctx, serial, want[len(want)-1], true)
				if err != nil {
					t.Fatal(err)
				}
				want = append(want, sampleToken(Greedy(), logits, want))
			}
			got, err := m.Generate(prompt, 4, Greedy(), WithBackend(cpu))
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("generation mismatch: %v vs %v, %v", got, want, err)
			}
		})
	}
}

// Compare public generation with the original token-at-a-time algorithm
// on a mapped Nano or Lightning checkpoint. No model download is needed.
func TestNemotronHCPUCheckpoint(t *testing.T) {
	m, prompt := nemotronHCPUFixture(t)
	for _, name := range []backend.Name{backend.CPU, backend.CPUQ8K} {
		if cpu, ok := backend.Get(name); ok {
			t.Run(string(name), func(t *testing.T) { checkNemotronHCPU(t, m, prompt, cpu) })
		}
	}
}

func checkNemotronHCPU(t *testing.T, m *quantNemotronH, prompt []int, cpu backend.Backend) {
	t.Helper()
	ctx := backend.NewContext().WithBackend(cpu)
	serial := m.newState()
	for i, id := range prompt {
		score := i == 1 || i == 2 || i == 3 || i == 7 || i == 14 || i == 15 || i == 16 || i == 31 || i == 63 || i == 129 || i == 513
		logits, err := m.decode(ctx, serial, id, score)
		if err != nil {
			t.Fatal(err)
		}
		if !score {
			continue
		}
		sampler := new(nemotronCPUProbe)
		if _, err := m.Generate(prompt[:i+1], 1, sampler, WithBackend(cpu)); err != nil {
			t.Fatal(err)
		}
		checkNemotronScores(t, i+1, rowLogits(logits), sampler.row)
	}
}

func checkNemotronScores(t *testing.T, rows int, a, b []float64) {
	t.Helper()
	if len(a) != len(b) || slices.Index(a, slices.Max(a)) != slices.Index(b, slices.Max(b)) {
		t.Fatalf("different greedy winner at %d", rows)
	}
	var dot, aa, bb, za, zb, tv float64
	ma, mb := slices.Max(a), slices.Max(b)
	for j, x := range a {
		y := b[j]
		dot += x * y
		aa += x * x
		bb += y * y
		za += math.Exp(x - ma)
		zb += math.Exp(y - mb)
	}
	for j, x := range a {
		tv += math.Abs(math.Exp(x-ma)/za-math.Exp(b[j]-mb)/zb) / 2
	}
	cosine := dot / math.Sqrt(aa*bb)
	t.Logf("%d rows: cosine %.9g TV %.9g", rows, cosine, tv)
	if !(cosine >= 0.995 && tv <= 0.10) {
		t.Fatalf("distribution changed at %d", rows)
	}
}

type nemotronCPUProbe struct{ row []float64 }

func (s *nemotronCPUProbe) Sample(v []float64) int {
	s.row = slices.Clone(v)
	return slices.Index(v, slices.Max(v))
}
func (s *nemotronCPUProbe) SampleWithHistory(v []float64, _ []int) int { return s.Sample(v) }

func nemotronHCPUFixture(t testing.TB) (*quantNemotronH, []int) {
	t.Helper()
	path := os.Getenv("GOAI_TEST_NEMOTRON_H_CPU")
	if path == "" {
		t.Skip("set GOAI_TEST_NEMOTRON_H_CPU to a Nemotron-H GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	tok, err := BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	m, err := loadQuantNemotronH(raw)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	ids := tok.Encode("The quick brown fox jumps over the lazy dog. Explain how to count the words in the following sentence. ")
	length := 130
	if m.context > 514 {
		length = 514
	}
	return m, slices.Repeat(ids, length/len(ids)+1)[:length]
}

func BenchmarkNemotronHCPUGeneration(b *testing.B) {
	m, prompt := nemotronHCPUFixture(b)
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Skip("requires CPU")
	}
	generate := func(n int) {
		b.Helper()
		if _, err := m.Generate(prompt[:n], 1, Greedy(), WithBackend(cpu)); err != nil {
			b.Fatal(err)
		}
	}
	generate(3)
	sizes := []int{4, 8, 15, 16, 17, 32, 64, 128}
	if len(prompt) >= 512 {
		sizes = append(sizes, 192, 512)
	}
	for _, n := range sizes {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			for b.Loop() {
				generate(n)
			}
		})
	}
}

func TestNemotronHLastPromptRow(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, raw := range []*gguf.RawFileHandle{testutil.DenseNemotronHFixture(t), testutil.NemotronHFixture(t)} {
		t.Run(raw.Metadata[ggufArch].(string), func(t *testing.T) {
			m, err := loadQuantNemotronH(raw)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			tokens := []int{1, 5, 8, 2, 7, 3, 11, 13, 9, 10, 15, 3, 4, 0, 9, 7, 14}
			for _, n := range []int{1, 2, 3, 4, 15, 16, 17} {
				all, last := m.newState(), m.newState()
				full, err := m.run(ctx, all, tokens[:n], n)
				if err != nil {
					t.Fatal(err)
				}
				got, err := m.run(ctx, last, tokens[:n], 1)
				if err != nil {
					t.Fatal(err)
				}
				if got.Shape()[0] != 1 || got.Shape()[1] != full.Shape()[1] {
					t.Fatalf("prompt %d: unexpected score shape %v", n, got.Shape())
				}
				for j, v := range rowLogits(got) {
					want := full.AtF64(n-1, j)
					if !(math.Abs(v-want) <= 1e-5*max(1, math.Abs(want))) {
						t.Fatalf("prompt %d score %d got %g want %g", n, j, v, want)
					}
				}
				// Requesting fewer scores must leave the entire prompt in the state.
				for _, id := range []int{6, 1} {
					a, err := m.decode(ctx, all, id, true)
					if err != nil {
						t.Fatal(err)
					}
					b, err := m.decode(ctx, last, id, true)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(rowLogits(a), rowLogits(b)) {
						t.Fatalf("prompt %d diverged on continuation %d", n, id)
					}
				}
			}
		})
	}
}

// Compare public generation with the single-token cache path at every
// short prompt length, including both CPU dispatch thresholds.
func TestNemotronMiniCPUShortPrompts(t *testing.T) {
	path := os.Getenv("GOAI_TEST_NEMOTRON_MINI_4B")
	if path == "" {
		t.Skip("requires Mini 4B Instruct Q4_K_M")
	}
	ctx := backend.NewContext()
	if ctx.Backend.Name() != backend.CPU {
		t.Skip("requires default CPU backend")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tok, err := SPMFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	model, err := QuantNemotronFromMappedGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	ids := tok.Encode("The quick brown fox jumps over the lazy dog. Explain how to count the words in the following sentence. ")
	prompt := slices.Repeat(ids, 17/len(ids)+1)[:17]
	cache := model.NewCache()
	for i, id := range prompt {
		want, err := model.DecodeStep(ctx, cache, id, i)
		if err != nil {
			t.Fatal(err)
		}
		sampler := new(nemotronCPUProbe)
		if _, err := model.Generate(prompt[:i+1], 1, sampler); err != nil {
			t.Fatal(err)
		}
		checkNemotronScores(t, i+1, rowLogits(want), sampler.row)
	}

	// The seven-token case changed a later greedy winner when Mini
	// used the two-row threshold from the hybrid model.
	ids = tok.Encode("Der schnelle braune Fuchs springt über den Zaun.")
	for _, n := range []int{7, 8, 15} {
		prompt := slices.Repeat(ids, n/len(ids)+1)[:n]
		got, err := model.Generate(prompt, 8, Greedy())
		if err != nil {
			t.Fatal(err)
		}
		want := slices.Clone(prompt)
		cache := model.NewCache()
		for i := 0; i < n+7; i++ {
			logits, err := model.DecodeStep(ctx, cache, want[i], i)
			if err != nil {
				t.Fatal(err)
			}
			if i >= n-1 {
				want = append(want, sampleToken(Greedy(), logits, want))
			}
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%d-token continuation got %v want %v", n, got[n:], want[n:])
		}
	}
}
