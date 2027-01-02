//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedGatedFFNAdd(t *testing.T) {
	if !Available() || DeviceName() != "Apple M2 Pro" || !SupportsPackedSwiGLU() {
		t.Skip("requires the M2 Pro half-precision prefill kernels")
	}
	for _, hidden := range []int{2048, 2304} {
		t.Run(fmt.Sprint(hidden), func(t *testing.T) { testMappedGatedFFNAdd(t, hidden) })
	}
}

func testMappedGatedFFNAdd(t *testing.T, hidden int) {
	const rows, width = 512, 2048
	rng := rand.New(rand.NewPCG(13, 31))
	values := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (2*rng.Float32() - 1) * .125
		}
		return v
	}
	g := tensor.WrapFloat32(tensor.Shape{hidden, width}, values(hidden*width))
	u := tensor.WrapFloat32(tensor.Shape{hidden, width}, values(hidden*width))
	d := tensor.WrapFloat32(tensor.Shape{width, hidden}, values(width*hidden))
	activations := values(rows * width)
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q5_K, gguf.Q6_K, gguf.Q8_0} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			path := filepath.Join(t.TempDir(), "ffn.gguf")
			f, err := os.Create(path)
			check(err)
			writeErr := gguf.WriteQuantized(f, &gguf.File{Version: 3, Tensors: map[string]*tensor.Tensor{
				"gate": g, "up": u, "down": d,
			}}, map[string]gguf.QuantType{"gate": qt, "up": qt, "down": qt})
			check(writeErr)
			info, err := f.Stat()
			check(err)
			page := int64(os.Getpagesize())
			check(f.Truncate((info.Size() + page - 1) / page * page))
			check(f.Close())
			model, err := gguf.OpenRawModel(path)
			check(err)
			t.Cleanup(func() { model.Close() })
			weight := func(name string) *mappedDecodeWeight {
				t.Helper()
				w, err := Backend{}.MapDecodeWeight(model, name)
				check(err)
				t.Cleanup(func() { w.Close() })
				return w.(*mappedDecodeWeight)
			}
			buf := func(data []float32) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF32(data)
				check(err)
				t.Cleanup(b.Release)
				return b
			}
			gate, up, down := weight("gate"), weight("up"), weight("down")
			x, want, got := buf(activations), buf(activations), buf(activations)
			gateOut, upOut := buf(make([]float32, rows*hidden)), buf(make([]float32, rows*hidden))
			product := buf(make([]float32, rows*width))
			ref, err := NewRecorder()
			check(err)
			defer ref.Free()
			ref.noWeightCache = true
			check(ref.QMatMulResident(x, gate, gateOut, rows))
			check(ref.QMatMulResident(x, up, upOut, rows))
			check(ref.BinaryN(gateOut, upOut, gateOut, 6, rows*hidden))
			check(ref.QMatMulResident(gateOut, down, product, rows))
			check(ref.BinaryN(product, want, want, 0, rows*width))
			check(ref.Finish())

			fast, err := NewRecorder()
			check(err)
			defer fast.Free()
			check(fast.Barrier())
			if used, err := fast.mappedGatedFFNAdd(x, gate, up, down, got, rows-1); err != nil || used || !fast.pendingBarrier {
				t.Fatalf("unsupported batch: used=%v barrier=%v error=%v", used, fast.pendingBarrier, err)
			}
			if used, err := fast.mappedGatedFFNAdd(x, gate, up, down, got, rows); err != nil || !used {
				t.Fatalf("mapped FFN: used=%v error=%v", used, err)
			}
			check(fast.Finish())
			a, b := make([]float32, len(activations)), make([]float32, len(activations))
			check(got.DownloadF32(a))
			check(want.DownloadF32(b))
			var squaredError, squaredReference, peakError, peak float64
			for i, v := range a {
				delta := math.Abs(float64(v - b[i]))
				ref := float64(b[i] - activations[i])
				squaredError += delta * delta
				squaredReference += ref * ref
				peakError = max(peakError, delta)
				peak = max(peak, math.Abs(ref))
			}
			if !(math.Sqrt(squaredError/squaredReference) <= .002 && peakError <= .01*peak) {
				t.Fatalf("FFN relative RMS error %g, peak error %g, peak reference %g",
					math.Sqrt(squaredError/squaredReference), peakError, peak)
			}

			// A partial tile must produce exactly the same live rows as a
			// complete tile and leave the rest of the residual untouched.
			const fullRows = 544
			input := values(fullRows * width)
			paddedX := buf(input)
			run := func(n int) []float32 {
				t.Helper()
				residual := buf(input)
				r, err := NewRecorder()
				check(err)
				defer r.Free()
				if used, err := r.mappedGatedFFNAdd(paddedX, gate, up, down, residual, n); err != nil || !used {
					t.Fatalf("%d rows: used=%v error=%v", n, used, err)
				}
				check(r.Finish())
				out := make([]float32, len(input))
				check(residual.DownloadF32(out))
				return out
			}
			full := run(fullRows)
			for _, n := range []int{513, 543} {
				out := run(n)
				if !slices.Equal(out[:n*width], full[:n*width]) || !slices.Equal(out[n*width:], input[n*width:]) {
					t.Fatalf("%d rows: FFN result or residual guard differs", n)
				}
			}
		})
	}
}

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
				handled, err := r.GatedFFNAdd(x, gu, down, got, rows)
				check(err)
				if native && qt == qtQ8_0 && (Backend{}).SupportsF32Q8Prefill() {
					// These projections read Q8_0 tiles directly and leave no
					// expanded weights for the fused path.
					if handled {
						t.Fatal("fused feed-forward path without expanded weights")
					}
					return
				}
				if !handled {
					t.Fatal("warm weights: not handled")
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
