//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestGatedFFNAdd(t *testing.T) {
	if !Available() || !SupportsPackedSwiGLU() {
		t.Skip("requires packed SwiGLU on Metal")
	}
	SetWeightCacheGB(0)
	SetWeightCacheGB(1)
	t.Cleanup(func() { SetWeightCacheGB(0); SetWeightCacheGB(4) })

	for _, qt := range []uint32{qtQ4_K, qtQ6_K, qtQ4_0, qtQ5_K, qtQ8_0} {
		batches, downQT := []int{33, 64, 127}, uint32(qtQ6_K)
		if qt != qtQ4_K && qt != qtQ6_K {
			batches, downQT = []int{256}, qt
		}
		if DeviceName() == "Apple M2 Pro" && (qt == qtQ4_0 || qt == qtQ8_0) {
			batches = append(batches, 512)
		}
		for _, rows := range batches {
			t.Run(fmt.Sprintf("q%d/rows%d", qt, rows), func(t *testing.T) {
				width, hidden := 512, 768
				native := rows == 512
				if native {
					width, hidden = 2048, 5632
				}
				raw := func(qt uint32, n, k, seed int) []byte {
					t.Helper()
					if qt != qtQ4_K && qt != qtQ6_K {
						input := make([]float32, n*k)
						if native {
							rng := rand.New(rand.NewPCG(uint64(seed), 31))
							for i := range input {
								input[i] = .125 * (2*rng.Float32() - 1)
							}
						} else {
							for i := range input {
								input[i] = .125 * float32(math.Sin(float64(i+seed)*.07))
							}
						}
						data, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, input), gguf.QuantType(qt))
						if err != nil {
							t.Fatal(err)
						}
						return data
					}
					data := mixedQGroupRaw(qt, n, k, seed)
					// Keep both projections and their product in the finite half range.
					block, scale := 144, 0
					if qt == qtQ6_K {
						block, scale = 210, 208
					}
					for i := scale; i < len(data); i += block {
						data[i], data[i+1] = 0, 0x0c
						if qt == qtQ4_K {
							data[i+2], data[i+3] = 0, 0x08
						}
					}
					return data
				}
				weight := func(data []byte, qt uint32, n, k int) *ResidentQWeight {
					t.Helper()
					w, err := uploadResident(data, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(func() { w.Close() })
					return w
				}
				buf := func(data []float32) *DeviceBuffer {
					t.Helper()
					b, err := NewDeviceBufferF32(data)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(b.Release)
					return b
				}
				rec := func() *Recorder {
					t.Helper()
					r, err := NewRecorder()
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(r.Free)
					return r
				}
				check := func(err error) {
					t.Helper()
					if err != nil {
						t.Fatal(err)
					}
				}
				g, u := raw(qt, hidden, width, 1), raw(qt, hidden, width, 13)
				gate, up := weight(g, qt, hidden, width), weight(u, qt, hidden, width)
				gu := weight(append(slices.Clone(g), u...), qt, 2*hidden, width)
				down := weight(raw(downQT, width, hidden, 31), downQT, width, hidden)
				input := make([]float32, rows*width)
				for i := range input {
					input[i] = float32(math.Sin(float64(i) * .07))
				}
				x, got, want := buf(input), buf(input), buf(input)
				gOut, uOut := buf(make([]float32, rows*hidden)), buf(make([]float32, rows*hidden))
				product := buf(make([]float32, rows*width))
				r := rec()
				check(r.Barrier())
				if handled, err := r.GatedFFNAdd(x, gu, down, got, rows); err != nil || handled || !r.pendingBarrier {
					t.Fatalf("cold weights: handled=%v barrier=%v err=%v", handled, r.pendingBarrier, err)
				}
				check(r.QMatMulResident(x, gate, gOut, rows))
				check(r.QMatMulResident(x, up, uOut, rows))
				check(r.BinaryN(gOut, uOut, gOut, 6, rows*hidden))
				check(r.QMatMulResident(gOut, down, product, rows))
				check(r.BinaryN(product, want, want, 0, rows*width))
				check(r.Finish())
				r = rec()
				check(r.QMatMulResident(x, gu, buf(make([]float32, rows*2*hidden)), rows))
				if handled, err := r.GatedFFNAdd(x, gu, down, got, rows); err != nil || handled {
					t.Fatalf("unfinished gate expansion: handled=%v err=%v", handled, err)
				}
				check(r.Finish())
				profiled := native && RecorderProfilingAvailable()
				if profiled {
					var err error
					r, err = NewProfilingRecorder(16)
					check(err)
					t.Cleanup(r.Free)
				} else {
					r = rec()
				}
				if handled, err := r.GatedFFNAdd(x, gu, down, got, rows); err != nil || !handled {
					t.Fatalf("warm weights: handled=%v err=%v", handled, err)
				}
				check(r.Finish())
				if profiled {
					profile, err := r.Profile()
					check(err)
					dispatches := 0
					for _, event := range profile.Events {
						if event.Label == "ffn.matmul.f16" {
							dispatches++
						}
					}
					if dispatches != 2 {
						t.Fatalf("native FP16 matrix dispatches: %d, want 2", dispatches)
					}
				}
				a, b := make([]float32, len(input)), make([]float32, len(input))
				check(got.DownloadF32(a))
				check(want.DownloadF32(b))
				var error2, reference2, peak, maxError float64
				for i, v := range a {
					delta := math.Abs(float64(v) - float64(b[i]))
					if math.IsNaN(delta) || math.IsInf(delta, 0) || (!native && delta != 0) {
						t.Fatalf("output[%d]=%g, want %g", i, v, b[i])
					}
					error2 += delta * delta
					reference2 += float64(b[i]) * float64(b[i])
					peak = max(peak, math.Abs(float64(b[i])))
					maxError = max(maxError, delta)
				}
				// Separate FP16 GEMM implementations round partial sums differently.
				// Measure relative error across the output and bound isolated errors.
				if native && (!(math.Sqrt(error2/reference2) <= .002) || maxError > .01*max(1, peak)) {
					t.Fatalf("native FP16 FFN NRMSE=%g, peak error=%g, peak reference=%g",
						math.Sqrt(error2/reference2), maxError, peak)
				}
				if slices.Equal(a, input) {
					t.Fatal("feed-forward path did not update the residual")
				}
			})
		}
	}
}
