package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/half"
)

// Exercise the vector packer independently of AMX availability. The
// non-unit row pitch and offset catch accidental dense-only addressing.
func TestHalfAMXTranspose(t *testing.T) {
	for _, bf := range []bool{false, true} {
		for _, width := range []int{16, 32} {
			k := (1 << 16) / width
			stride := k + 7
			src := make([]uint16, width*stride+1)
			for i := range width {
				for j := range k {
					src[1+i*stride+j] = uint16(i*k + j)
				}
			}
			dst := make([]float64, width*k+2)
			dst[0], dst[len(dst)-1] = 3, 5
			packHalfAMX(dst[1:len(dst)-1], src[1:], width, k, stride, 1, bf)
			if dst[0] != 3 || dst[len(dst)-1] != 5 {
				t.Fatal("panel overrun")
			}
			for i := range width {
				for j := range k {
					w := src[1+i*stride+j]
					want := float64(half.WidenF16(w))
					if bf {
						want = float64(half.WidenBF16(w))
					}
					got := dst[1+j*width+i]
					if math.Float64bits(got) != math.Float64bits(want) {
						t.Fatalf("bf16=%v width=%d word=%04x got %x want %x", bf, width, w, math.Float64bits(got), math.Float64bits(want))
					}
				}
			}
		}
	}
}

func TestHalfAMXStore(t *testing.T) {
	const rows, cols, stride = 16, 32, 45
	const guard = 0x5ca1
	for _, bf := range []bool{false, true} {
		store := storeAMXF16
		narrow := half.NarrowF16
		if bf {
			if !half.NativeBF16() {
				continue
			}
			store, narrow = storeAMXBF16, half.NarrowBF16
		}
		var src [rows * cols]float64
		var dst [rows*stride + 2]uint16
		for i := range dst {
			dst[i] = guard
		}
		for i := range src {
			src[i] = math.Ldexp(float64(i%37-18)/13, i%301-151)
		}
		copy(src[:], []float64{math.Copysign(0, -1), 0, math.Inf(-1), math.Inf(1), 65520, 0x1p-25, 0x1p-134, 1 + 0x1p-11, 1 + 0x1p-8, math.Nextafter(1+0x1p-11, 2)})
		if !store(&dst[1], &src[0], stride) {
			t.Fatal("finite or infinite tile declined")
		}
		for i, v := range dst {
			want := uint16(guard)
			if i > 0 && i <= rows*stride && (i-1)%stride < cols {
				want = narrow(float32(src[(i-1)/stride*cols+(i-1)%stride]))
			}
			if v != want {
				t.Fatalf("bf16=%v index=%d got %04x want %04x", bf, i, v, want)
			}
		}
		for _, i := range []int{0, 7, 8, 15, 16, 31, 255, 511} {
			prev := src[i]
			src[i] = math.NaN()
			if store(&dst[1], &src[0], stride) {
				t.Fatalf("bf16=%v NaN lane %d must replay", bf, i)
			}
			src[i] = prev
		}
	}
}
