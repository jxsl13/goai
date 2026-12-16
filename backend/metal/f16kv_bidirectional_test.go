//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
)

// TestF16KVBidirectionalAttention covers the query block that a Gemma 3 image
// occupies: non-causal rows that see every key after them, while a sliding
// window still drops keys too far before each row, matching the reference
// backend (llama.cpp's LLAMA_SWA_TYPE_STANDARD with causal attention off).
func TestF16KVBidirectionalAttention(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	ref, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("reference backend unavailable")
	}
	const heads, kvHeads = 4, 1
	rng := rand.New(rand.NewPCG(3, 4))
	for _, dk := range []int{128, 256} {
		for _, c := range []struct{ sq, sk, window int }{
			{6, 6, 0}, {6, 20, 0}, {6, 20, 9}, {32, 40, 12}, {48, 300, 64}, {256, 261, 0}, {256, 1300, 1024},
		} {
			t.Run(fmt.Sprintf("dk%d/sq%d/sk%d/w%d", dk, c.sq, c.sk, c.window), func(t *testing.T) {
				random := func(n int) []float32 {
					x := make([]float32, n)
					for i := range x {
						x[i] = float32(rng.NormFloat64())
					}
					return x
				}
				dm, kvDim := heads*dk, kvHeads*dk
				q, k, v := random(c.sq*dm), random(c.sk*kvDim), random(c.sk*kvDim)
				tensor.RoundToHalfF32(k, k, tensor.F16)
				tensor.RoundToHalfF32(v, v, tensor.F16)
				scale := float32(1 / math.Sqrt(float64(dk)))
				want, err := backend.Execute(backend.NewContext().WithBackend(ref), backend.OpMHA, []*tensor.Tensor{
					tensor.WrapFloat32(tensor.Shape{c.sq, dm}, q),
					tensor.WrapFloat32(tensor.Shape{c.sk, kvDim}, k),
					tensor.WrapFloat32(tensor.Shape{c.sk, kvDim}, v),
				}, backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Window: c.window})
				if err != nil {
					t.Fatal(err)
				}
				f32 := func(data []float32) *DeviceBuffer {
					b, err := NewDeviceBufferF32(data)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(b.Release)
					return b
				}
				f16 := func(data []float32) *DeviceBuffer {
					b, err := NewDeviceBufferF16Zeros(len(data))
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(b.Release)
					return b
				}
				qb, out := f32(q), f32(make([]float32, c.sq*dm))
				k16, v16 := f16(k), f16(v)
				r, err := NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				if err := firstError(
					r.CopyF32ToF16(f32(k), 0, k16, 0, len(k)),
					r.CopyF32ToF16(f32(v), 0, v16, 0, len(v)),
					r.MHAF16KV(qb, k16, v16, out, c.sq, c.sk, dm, heads, kvHeads, dk, 0, c.window, scale),
					r.Finish(),
				); err != nil {
					t.Fatal(err)
				}
				check := func(name string, out *DeviceBuffer) {
					got := make([]float32, c.sq*dm)
					if err := out.DownloadF32(got); err != nil {
						t.Fatal(err)
					}
					for i, w := range want[0].Contiguous().Storage().F32() {
						if math.Abs(float64(got[i]-w)) > 2e-3 {
							t.Fatalf("%s: row %d channel %d = %g, reference %g", name, i/dm, i%dm, got[i], w)
						}
					}
				}
				check("f16 cache", out)
				if dk <= 128 {
					// Float32 keys take the recorder's float32 kernels.
					out32 := f32(make([]float32, c.sq*dm))
					r32, err := NewRecorder()
					if err != nil {
						t.Fatal(err)
					}
					defer r32.Free()
					if err := firstError(r32.MHA(qb, f32(k), f32(v), out32, c.sq, c.sk, dm, heads, kvHeads, dk, 0, c.window, scale), r32.Finish()); err != nil {
						t.Fatal(err)
					}
					check("f32 keys", out32)
				}
			})
		}
	}
}

func firstError(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
