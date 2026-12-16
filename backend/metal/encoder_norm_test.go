//go:build darwin && cgo

package metal_test

import (
	"math"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
)

func TestEncoderNormMatchesSplit(t *testing.T) {
	skipNoGPU(t)
	const rows = 17
	const eps = 1e-6
	for _, dim := range []int{256, 512, 768, 1024} {
		t.Run(strconv.Itoa(dim), func(t *testing.T) {
			r, err := (metal.Backend{}).NewDecodeRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			fused := r.(interface {
				SandwichNorm(residual, update, post, pre, out gpudecode.Buffer, rows, dim int, eps float32) error
				HeadNormRoPE(q, k, qGain, kGain, inv gpudecode.Buffer, rows, heads, kvHeads, dim int, eps float32) error
			})
			data := func(n, seed int) *metal.DeviceBuffer {
				vals := make([]float32, n)
				for i := range vals {
					vals[i] = float32(math.Sin(float64(i+seed) * 0.073))
				}
				return profileBuffer(t, vals)
			}
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			compare := func(name string, x, y *metal.DeviceBuffer, n int) {
				t.Helper()
				got, want := make([]float32, n), make([]float32, n)
				check(x.DownloadF32(got))
				check(y.DownloadF32(want))
				for i, v := range got {
					if !(math.Abs(float64(v-want[i])) <= 3e-6) {
						t.Fatalf("%s[%d]=%g want %g", name, i, v, want[i])
					}
				}
			}
			size := rows * dim
			x, ref := data(size, 1), data(size, 1)
			update, post, pre := data(size, 27), data(dim, 11), data(dim, 9)
			out, want := data(size, 8), data(size, 10)
			if err := fused.SandwichNorm(x, update, post, pre, x, rows, dim, eps); err == nil {
				t.Fatal("accepted overlapping outputs")
			}
			if err := fused.SandwichNorm(x, update, post, pre, out, rows+1, dim, eps); err == nil {
				t.Fatal("accepted a short buffer")
			}
			check(fused.SandwichNorm(x, update, post, pre, out, rows, dim, eps))
			check(r.RMSNorm(update, post, want, rows, dim, eps))
			check(r.Binary(ref, want, ref, gpudecode.BinaryAdd))
			check(r.RMSNorm(ref, pre, want, rows, dim, eps))
			const heads = 3
			width := dim / 4
			q, qRef := data(rows*heads*width, 4), data(rows*heads*width, 4)
			k, kRef := data(rows*width, 7), data(rows*width, 7)
			qg, kg, inv := data(width, 8), data(width, 17), data(width/2, 1)
			if err := fused.HeadNormRoPE(q, q, qg, kg, inv, rows, heads, 1, width, eps); err == nil {
				t.Fatal("accepted overlapping query and key buffers")
			}
			check(fused.HeadNormRoPE(q, k, qg, kg, inv, rows, heads, 1, width, eps))
			check(r.RMSNorm(qRef, qg, qRef, rows*heads, width, eps))
			check(r.RMSNorm(kRef, kg, kRef, rows, width, eps))
			check(r.RoPEAt(qRef, inv, qRef, 0, rows, heads*width, heads, width, width/2, 0, 1))
			check(r.RoPEAt(kRef, inv, kRef, 0, rows, width, 1, width, width/2, 0, 1))
			check(r.Finish())
			compare("residual", x, ref, size)
			compare("normalized", out, want, size)
			compare("queries", q, qRef, rows*heads*width)
			compare("keys", k, kRef, rows*width)
		})
	}
}
