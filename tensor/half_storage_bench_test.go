package tensor

import "testing"

func BenchmarkCastHalfStorage(b *testing.B) {
	x := New(F32, Shape{1024, 1024})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(i%251-125) / 257
	}
	for _, dt := range []Dtype{F16, BF16} {
		b.Run(dt.String(), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				x.Cast(dt)
			}
		})
	}
}
