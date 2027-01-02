//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gemmatext"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// These prefix lengths produced different top tokens with a batched and
// a serial external decoder. Check them against the same scalar forward
// pass, including all eight partitions of the shortest prefix.
func TestGemma3MetalPromptSplits(t *testing.T) {
	path := os.Getenv("GOAI_TEST_GEMMA3_GGUF")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and the pinned Gemma 3 1B IT Q4_K_M checkpoint")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, c, err := loadGemma3MetalWeights(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	lengths := []int{4, 10, 18, 22}
	ids := make([]int, slices.Max(lengths))
	for i := range ids {
		ids[i] = 32 + (101*i+71*(i/13))%4096
	}
	d, err := NewMetalFromGGUF(raw, 1280)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	want := gemmaPrompt64(t, c, ids, lengths)
	for i, n := range lengths {
		maskCount := 1
		if n == 4 {
			maskCount = 1 << (n - 1)
		}
		for mask := range maskCount {
			start := 0
			var got []float32
			for j := range n {
				if j+1 < n && mask&(1<<j) == 0 {
					continue
				}
				got, err = d.StepNLast(ids[start:j+1], start)
				if err != nil {
					t.Fatal(err)
				}
				start = j + 1
			}
			checkGemmaPrompt(t, n, mask, got, want[i*d.Vocab():][:d.Vocab()])
		}
	}
}

func checkGemmaPrompt(t *testing.T, n, mask int, got []float32, want []float64) {
	t.Helper()
	peak := slices.Max(want)
	top := slices.Index(want, peak)
	mass := 0.0
	for _, v := range want {
		mass += math.Exp(v - peak)
	}
	if len(got) != len(want) {
		t.Fatalf("split %03b: got %d logits, want %d", mask, len(got), len(want))
	}
	best := sampling.Argmax(got)
	total := 0.0
	for _, v := range got {
		total += math.Exp(float64(v) - float64(got[best]))
	}
	tv := 0.0
	for i, v := range got {
		tv += math.Abs(math.Exp(float64(v)-float64(got[best]))/total-math.Exp(want[i]-peak)/mass) / 2
	}
	if best != top || !(tv <= 0.02) {
		t.Errorf("%d rows, split %03b: top %d, want %d, total variation %g", n, mask, best, top, tv)
	}
}

// This oracle shares the GGUF reader and loaded geometry. It uses float64
// arithmetic after unpacking, without the inference kernels or KV cache.
// The short prompt fits entirely inside every local window.
func gemmaPrompt64(t *testing.T, c gemmatext.DenseModel, ids, lengths []int) []float64 {
	em := make([]float32, len(ids)*c.Dim)
	if err := c.Embedding.GatherRowsF32(em, ids); err != nil {
		t.Fatal(err)
	}
	x := make([]float64, len(em))
	for i, v := range em {
		x[i] = float64(v) * math.Sqrt(float64(c.Dim))
	}
	norm := func(x []float64, g []float32) []float64 {
		out := make([]float64, len(x))
		d := len(g)
		for start := 0; start < len(x); start += d {
			s := 0.0
			for _, v := range x[start : start+d] {
				s += v * v
			}
			inv := 1 / math.Sqrt(s/float64(d)+float64(c.Epsilon))
			for i, v := range g {
				out[start+i] = x[start+i] * float64(v) * inv
			}
		}
		return out
	}
	for _, l := range c.Layers {
		z := norm(x, l.AttentionNorm)
		q := norm(gemmaProject64(t, z, l.Query), l.QueryNorm)
		k := norm(gemmaProject64(t, z, l.Key), l.KeyNorm)
		v := gemmaProject64(t, z, l.Value)
		att := gemmaAttention64(l, q, k, v, len(ids))
		for i, h := range norm(gemmaProject64(t, att, l.AttentionOutput), l.PostAttentionNorm) {
			x[i] += h
		}
		z = norm(x, l.FFNNorm)
		g, u := gemmaProject64(t, z, l.Gate), gemmaProject64(t, z, l.Up)
		for i, h := range g {
			g[i] = h * 0.5 * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(h+0.044715*h*h*h))) * u[i]
		}
		for i, h := range norm(gemmaProject64(t, g, l.Down), l.PostNorm) {
			x[i] += h
		}
	}
	// Causality lets all four prefixes share the layer computation.
	selected := make([]float64, 0, len(lengths)*c.Dim)
	for _, n := range lengths {
		selected = append(selected, x[(n-1)*c.Dim:n*c.Dim]...)
	}
	return gemmaProject64(t, norm(selected, c.FinalNorm), c.Output)
}

// Bound temporary storage even for the vocabulary projection.
func gemmaProject64(t *testing.T, x []float64, w *nn.QuantLinear) []float64 {
	const chunk = 128
	y := make([]float64, len(x)/w.In*w.Out)
	weight := gguf.QuantTensor{Data: w.Weight, GGType: uint32(w.QT), Shape: tensor.Shape{w.Out, w.In}}
	tmp := make([]float32, chunk*w.In)
	idx := make([]int, chunk)
	for j := 0; j < w.Out; j += chunk {
		n := min(chunk, w.Out-j)
		for i := range n {
			idx[i] = j + i
		}
		if err := weight.GatherRowsF32(tmp[:n*w.In], idx[:n]); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			for r := range len(x) / w.In {
				s := 0.0
				for k, v := range x[r*w.In:][:w.In] {
					s += v * float64(tmp[i*w.In+k])
				}
				y[r*w.Out+j+i] = s
			}
		}
	}
	return y
}

func gemmaAttention64(l gemmatext.DenseLayer, q, k, v []float64, rows int) []float64 {
	d := l.HeadWidth
	for _, u := range [][]float64{q, k} {
		for j := 0; j < len(u); j += d {
			pos := j / (len(u) / rows)
			for i, f := range l.Frequencies {
				sn, cs := math.Sincos(f * float64(pos))
				a, b := j+i, j+i+d/2
				u[a], u[b] = cs*u[a]-sn*u[b], sn*u[a]+cs*u[b]
			}
		}
	}
	att := make([]float64, len(q))
	for i := range rows {
		for h := range l.Heads {
			start := (i*l.Heads + h) * d
			off := h * l.KVHeads / l.Heads
			a := make([]float64, i+1)
			mx := math.Inf(-1)
			for j := range a {
				for p := range d {
					a[j] += q[start+p] * k[(j*l.KVHeads+off)*d+p]
				}
				a[j] *= l.AttentionScale
				mx = max(mx, a[j])
			}
			den := 0.0
			for j := range a {
				a[j] = math.Exp(a[j] - mx)
				den += a[j]
			}
			for j, w := range a {
				for p := range d {
					att[start+p] += v[(j*l.KVHeads+off)*d+p] * w / den
				}
			}
		}
	}
	return att
}
