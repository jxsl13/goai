package half

import (
	"fmt"
	"math"
	"testing"
)

// Include exact zeros, tiny gradients, and an odd final tile.
// Buffers are reused as they are in mixed-precision optimizers.
func BenchmarkHalfConvert(b *testing.B) {
	for _, n := range []int{1024, 65539, 1 << 20} {
		for _, kind := range []string{"normal", "sparse", "tiny", "special"} {
			f := make([]float32, n)
			h := make([]uint16, n)
			for i := range f {
				x := uint16(0x3400 + i%1024)
				if i%2 == 1 {
					x |= 0x8000
				}
				switch kind {
				case "sparse":
					if i%4 != 0 {
						x = 0
					}
				case "tiny":
					x = x&0x8000 | uint16(i%1024)
				case "special":
					if i%257 == 0 {
						x = 0x7c01
					}
				}
				h[i] = x
				f[i] = WidenF16(x)
			}
			b.Run(fmt.Sprintf("widen-%s-%d", kind, n), func(b *testing.B) {
				out := make([]float32, n)
				b.ReportAllocs()
				for b.Loop() {
					WidenF16Words(out, h)
				}
			})
			b.Run(fmt.Sprintf("narrow-%s-%d", kind, n), func(b *testing.B) {
				out := make([]uint16, n)
				b.ReportAllocs()
				for b.Loop() {
					NarrowF16Words(out, f)
				}
			})
		}
	}
}

// Exercise ordinary gradients, sparse and subnormal values, both
// parities of rounding ties, and infrequent signaling NaNs.
func BenchmarkBF16Narrow(b *testing.B) {
	for _, n := range []int{1024, 65539, 1 << 20} {
		for _, kind := range []string{"normal", "sparse", "tiny", "ties", "special"} {
			f := make([]float32, n)
			for i := range f {
				bits := uint32(0x3e000000) | uint32(i*7919)&0x7fffff | uint32(i%2)<<31
				switch kind {
				case "sparse":
					if i%4 != 0 {
						bits = 0
					}
				case "tiny":
					bits &= 0x807fffff
				case "ties":
					bits = bits&0xffff0000 | 0x8000
				case "special":
					if i%257 == 0 {
						bits = 0x7f800001
					}
				}
				f[i] = math.Float32frombits(bits)
			}
			b.Run(fmt.Sprintf("narrow-%s-%d", kind, n), func(b *testing.B) {
				out := make([]uint16, n)
				b.ReportAllocs()
				for b.Loop() {
					NarrowBF16Words(out, f)
				}
			})
		}
	}
}
