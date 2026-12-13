//go:build vulkan && cgo

package vulkan

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func deltaValues(n int, scale, phase float64) []float32 {
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(scale * math.Sin(float64(i)*0.043+phase))
	}
	return values
}

func deltaBuffer(t *testing.T, data []float32) gpudecode.Buffer {
	t.Helper()
	b, err := (Backend{}).NewDecodeBuffer(data)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Release)
	return b
}

func deltaRecorder(t *testing.T) decodeRecorder {
	t.Helper()
	r, err := (Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(r.Free)
	return r.(decodeRecorder)
}

func checkDeltaValues(t *testing.T, name string, b gpudecode.Buffer, want []float32) {
	t.Helper()
	got := make([]float32, len(want))
	if err := b.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, value := range want {
		if delta := math.Abs(float64(got[i] - value)); !(delta < 2e-5*max(1, math.Abs(float64(value)))) {
			t.Fatalf("%s[%d] = %g, CPU = %g", name, i, got[i], value)
		}
	}
}

func TestVulkanPrepareGatedDelta128(t *testing.T) {
	if !Available() {
		t.Skip("requires Vulkan")
	}
	const tokens, keys, values, taps = 3, 1, 2, 4
	const width = (2*keys + values) * gatedDeltaWidth
	const stride = width + gatedDeltaWidth
	qkv := deltaValues(tokens*stride, 0.6, 0.1)
	filters := deltaValues(taps*width, 0.4, 0.2)
	history := deltaValues((taps-1)*width, 0.7, 0.3)
	proj := deltaValues(2*tokens*values, 0.9, 0.4)
	bias := []float32{-8, 0.3}
	rate := []float32{-0.9, -1.2}
	wantQ, wantK, wantV := make([]float32, tokens*keys*gatedDeltaWidth), make([]float32, tokens*keys*gatedDeltaWidth), make([]float32, tokens*values*gatedDeltaWidth)
	wantDecay, wantBeta := make([]float32, tokens*values), make([]float32, tokens*values)
	for token := range tokens {
		for head := range 2*keys + values {
			var value [gatedDeltaWidth]float64
			var square float64
			for c := range gatedDeltaWidth {
				i := head*gatedDeltaWidth + c
				for tap := range taps {
					row := token + tap + 1 - taps
					var x float32
					if row < 0 {
						x = history[(row+taps-1)*width+i]
					} else {
						x = qkv[row*stride+i]
					}
					value[c] += float64(x) * float64(filters[tap*width+i])
				}
				value[c] /= 1 + math.Exp(-value[c])
				square += value[c] * value[c]
			}
			for c := range gatedDeltaWidth {
				switch {
				case head < keys:
					wantQ[(token*keys+head)*gatedDeltaWidth+c] = float32(value[c] / math.Sqrt((square+1e-6)*gatedDeltaWidth))
				case head < 2*keys:
					wantK[(token*keys+head-keys)*gatedDeltaWidth+c] = float32(value[c] / math.Sqrt(square+1e-6))
				default:
					wantV[(token*values+head-2*keys)*gatedDeltaWidth+c] = float32(value[c])
				}
			}
		}
		for head := range values {
			alpha := float64(proj[token*2*values+values+head] + bias[head])
			wantDecay[token*values+head] = float32(math.Exp(float64(rate[head]) * math.Log1p(math.Exp(alpha))))
			wantBeta[token*values+head] = float32(1 / (1 + math.Exp(-float64(proj[token*2*values+head]))))
		}
	}
	q, k, v := deltaBuffer(t, make([]float32, len(wantQ))), deltaBuffer(t, make([]float32, len(wantK))), deltaBuffer(t, make([]float32, len(wantV)))
	d, b := deltaBuffer(t, make([]float32, len(wantDecay))), deltaBuffer(t, make([]float32, len(wantBeta)))
	r := deltaRecorder(t)
	if err := r.PrepareGatedDelta128(deltaBuffer(t, qkv), deltaBuffer(t, proj), deltaBuffer(t, filters),
		deltaBuffer(t, history), deltaBuffer(t, bias), deltaBuffer(t, rate), q, k, v, d, b, tokens, keys, values, taps, stride); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	checkDeltaValues(t, "query", q, wantQ)
	checkDeltaValues(t, "key", k, wantK)
	checkDeltaValues(t, "value", v, wantV)
	checkDeltaValues(t, "decay", d, wantDecay)
	checkDeltaValues(t, "beta", b, wantBeta)
}

func TestVulkanGatedDelta128(t *testing.T) {
	if !computeShuffle32Supported {
		t.Skip("requires Vulkan compute subgroups with 32-lane shuffle")
	}
	const tokens, keys, heads, width = 3, 2, 4, gatedDeltaWidth
	query := deltaValues(tokens*keys*width, 0.08, 0.7)
	key := deltaValues(tokens*keys*width, 0.1, 0.6)
	values := deltaValues(tokens*heads*width, 0.3, 0.8)
	initial := deltaValues(heads*width*width, 0.04, 0.9)
	decay, beta := deltaValues(tokens*heads, 0.2, 1), deltaValues(tokens*heads, 0.2, 2)
	wantState := slices.Clone(initial)
	wantOut := make([]float32, len(values))
	for i := range decay {
		decay[i] += 0.6
		beta[i] += 0.4
	}
	for token := range tokens {
		for head := range heads {
			pos := token*heads + head
			keyBase := (token*keys + head%keys) * width
			for feature := range width {
				start := (head*width + feature) * width
				row := wantState[start : start+width]
				var prediction float32
				for c := range row {
					row[c] *= decay[pos]
					prediction += row[c] * key[keyBase+c]
				}
				delta := (values[pos*width+feature] - prediction) * beta[pos]
				var result float32
				for c := range row {
					row[c] += key[keyBase+c] * delta
					result += row[c] * query[keyBase+c]
				}
				wantOut[pos*width+feature] = result
			}
		}
	}
	state, out := deltaBuffer(t, initial), deltaBuffer(t, make([]float32, len(wantOut)))
	r := deltaRecorder(t)
	if err := r.GatedDelta128(deltaBuffer(t, query), deltaBuffer(t, key), deltaBuffer(t, values),
		deltaBuffer(t, decay), deltaBuffer(t, beta), state, out, tokens, keys, heads); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	checkDeltaValues(t, "projection", out, wantOut)
	checkDeltaValues(t, "state", state, wantState)
}

func TestVulkanGatedDeltaOutput128(t *testing.T) {
	if !Available() {
		t.Skip("requires Vulkan")
	}
	const tokens, heads, width = 2, 2, gatedDeltaWidth
	const stride, offset, eps = heads*width + 23, 13, 1e-4
	input := deltaValues(tokens*heads*width, 0.5, 0.1)
	gate := deltaValues(tokens*stride, 0.7, 0.2)
	gain := deltaValues(width, 0.4, 0.3)
	for _, tc := range []struct {
		name string
		silu bool
	}{{"sigmoid", false}, {"SiLU in-place", true}} {
		t.Run(tc.name, func(t *testing.T) {
			want := make([]float32, len(input))
			for token := range tokens {
				for head := range heads {
					base := (token*heads + head) * width
					var squared float64
					for i := range width {
						x := float64(input[base+i])
						squared += x * x
					}
					norm := 1 / math.Sqrt(squared/width+eps)
					for i := range width {
						logit := float64(gate[token*stride+offset+head*width+i])
						g := 1 / (1 + math.Exp(-logit))
						if tc.silu {
							g *= logit
						}
						want[base+i] = float32(float64(input[base+i]) * norm * float64(gain[i]) * g)
					}
				}
			}
			in := deltaBuffer(t, input)
			out := in
			if !tc.silu {
				out = deltaBuffer(t, make([]float32, len(input)))
			}
			r := deltaRecorder(t)
			if err := r.gatedDeltaOutput128(in, deltaBuffer(t, gate), deltaBuffer(t, gain), out, tokens, heads, stride, offset, eps, tc.silu); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			checkDeltaValues(t, "output", out, want)
		})
	}
}
