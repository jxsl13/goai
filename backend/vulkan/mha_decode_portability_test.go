//go:build vulkan && cgo

package vulkan

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// A zero query makes the expected softmax a uniform mean. Missing or
// duplicated keys are observable across subgroup and context boundaries.
func TestDecodeAttentionKeyCoverage(t *testing.T) {
	if !Available() {
		t.Skip("no Vulkan compute device")
	}
	const heads, kvHeads, dk = 4, 2, 4
	const dm, kvDim = heads * dk, kvHeads * dk
	for _, shape := range [][2]int{{1, 31}, {1, 32}, {1, 33}, {1, 255}, {1, 257}, {3, 33}} {
		sq, sk := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", sq, sk), func(t *testing.T) {
			q := make([]float32, sq*dm)
			k := make([]float32, sk*kvDim)
			v := make([]float32, len(k))
			for j := range sk {
				for c := range kvDim {
					v[j*kvDim+c] = float32(j) + float32(c)/8
				}
			}
			check := func(t *testing.T, out []float32) {
				t.Helper()
				for i := range sq {
					for h := range heads {
						for f := range dk {
							expected := float64(sk-sq+i)/2 + float64((h/(heads/kvHeads))*dk+f)/8
							actual := float64(out[i*dm+h*dk+f])
							if !(math.Abs(actual-expected) < 1e-4) {
								t.Fatalf("row %d head %d feature %d: got %g, want %g", i, h, f, actual, expected)
							}
						}
					}
				}
			}
			t.Run("eager", func(t *testing.T) {
				ins := []*tensor.Tensor{tensor.FromFloat32(tensor.Shape{sq, dm}, q), tensor.FromFloat32(tensor.Shape{sk, kvDim}, k), tensor.FromFloat32(tensor.Shape{sk, kvDim}, v)}
				out, err := mhaF32(backend.NewContext(), ins, backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: true})
				if err != nil {
					t.Fatal(err)
				}
				check(t, out[0].Storage().F32())
			})
			t.Run("recorder", func(t *testing.T) {
				buffer := func(x []float32) *DeviceBuffer {
					b, err := NewDeviceBufferF32(x)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(b.Release)
					return b
				}
				const off = 7
				qb, kb, vb := buffer(append(make([]float32, off), q...)), buffer(k), buffer(v)
				out := make([]float32, len(q))
				ob := buffer(out)
				rec, err := NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err = rec.MHAAt(qb, kb, vb, ob, off, sq, sk, dm, heads, kvHeads, dk, 1, 0, 1); err != nil {
					t.Fatal(err)
				}
				if err = rec.Finish(); err != nil {
					t.Fatal(err)
				}
				if err = ob.DownloadF32(out); err != nil {
					t.Fatal(err)
				}
				check(t, out)
			})
		})
	}
}
