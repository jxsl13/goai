//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestFlashMMCachedCausalMask(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const heads, kvHeads, dk = 4, 2, 64
	const dm, kvDim = heads * dk, kvHeads * dk
	for _, shape := range [][2]int{{3, 5}, {32, 160}, {33, 165}, {65, 65}, {64, 1600}} {
		sq, sk := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", sq, sk), func(t *testing.T) {
			q := make([]float32, sq*dm)
			k, v := make([]float32, sk*kvDim), make([]float32, sk*kvDim)
			for i := range sq {
				for h := range heads {
					q[i*dm+h*dk] = float32(1+(i+h)%5) / 4
				}
			}
			for j := range sk {
				for h := range kvHeads {
					k[j*kvDim+h*dk] = float32((j+7*h)%23-11) / 8
					for d := range dk {
						v[j*kvDim+h*dk+d] = float32((j+2*h+d)%97) / 64
					}
				}
			}
			qb, kb, vb := profileBuffer(t, q), profileBuffer(t, k), profileBuffer(t, v)
			for _, half := range []bool{false, true} {
				t.Run(fmt.Sprintf("half=%t", half), func(t *testing.T) {
					ob := profileBuffer(t, make([]float32, len(q)))
					rec, err := metal.NewRecorder()
					if err != nil {
						t.Fatal(err)
					}
					defer rec.Free()
					if half {
						hk, err := metal.NewDeviceBufferF16Zeros(len(k))
						if err != nil {
							t.Fatal(err)
						}
						defer hk.Release()
						hv, err := metal.NewDeviceBufferF16Zeros(len(v))
						if err != nil {
							t.Fatal(err)
						}
						defer hv.Release()
						if err := rec.CopyF32ToF16(kb, 0, hk, 0, len(k)); err != nil {
							t.Fatal(err)
						}
						if err := rec.CopyF32ToF16(vb, 0, hv, 0, len(v)); err != nil {
							t.Fatal(err)
						}
						if err := rec.FastCachedAttentionF16KV(qb, hk, hv, ob, sq, sk, heads, kvHeads, dk, 1); err != nil {
							t.Fatal(err)
						}
					} else if err := rec.FlashMM(qb, kb, vb, ob, sq, sk, dm, heads, kvHeads, 1, 1); err != nil {
						t.Fatal(err)
					}
					if err := rec.Finish(); err != nil {
						t.Fatal(err)
					}
					got := make([]float32, len(q))
					if err := ob.DownloadF32(got); err != nil {
						t.Fatal(err)
					}
					for i := range sq {
						for h := range heads {
							kvHead := h / (heads / kvHeads)
							var sum float64
							var weighted [dk]float64
							for j := 0; j <= sk-sq+i; j++ {
								base := j*kvDim + kvHead*dk
								w := math.Exp(float64(q[i*dm+h*dk]) * float64(k[base]))
								sum += w
								for d := range weighted {
									weighted[d] += w * float64(v[base+d])
								}
							}
							for d, value := range weighted {
								want := value / sum
								v := float64(got[i*dm+h*dk+d])
								if !(math.Abs(v-want) <= 3e-6) {
									t.Fatalf("row %d head %d feature %d = %g, want %g", i, h, d, v, want)
								}
							}
						}
					}
				})
			}
		})
	}
}
