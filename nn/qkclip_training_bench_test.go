package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkQKProbeF32(b *testing.B) {
	for _, tc := range []struct {
		q, k, heads, dk int
		causal          bool
	}{
		{64, 64, 4, 64, true},
		{256, 256, 8, 64, true},
		{512, 512, 8, 64, false},
		{1024, 1024, 8, 128, true},
		{259, 413, 8, 64, true},
		{128, 256, 4, 37, false},
	} {
		b.Run(fmt.Sprintf("q%d-k%d-h%d-d%d-c%t", tc.q, tc.k, tc.heads, tc.dk, tc.causal), func(b *testing.B) {
			q := tensor.New(tensor.F32, tensor.Shape{tc.q, tc.heads * tc.dk})
			k := tensor.New(tensor.F32, tensor.Shape{tc.k, tc.heads * tc.dk})
			for i := range q.Storage().F32() {
				q.Storage().F32()[i] = float32((i*37+3)%251-125) / 64
			}
			for i := range k.Storage().F32() {
				k.Storage().F32()[i] = float32((i*53+7)%239-119) / 64
			}
			scale := 1 / math.Sqrt(float64(tc.dk))
			if _, err := nn.MaxAttentionLogits(q, k, tc.heads, scale, tc.causal); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := nn.MaxAttentionLogits(q, k, tc.heads, scale, tc.causal); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQKClipWeights(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64, tensor.F16, tensor.BF16} {
		b.Run(dt.String(), func(b *testing.B) {
			const heads = 16
			q := tensor.Full(dt, tensor.Shape{2048, 2048}, 1)
			k := tensor.Full(dt, tensor.Shape{2048, 2048}, -1)
			var maxima [heads]float64
			for h := range heads {
				if h%4 == 0 {
					maxima[h] = 256
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				if n, err := nn.QKClip(q, k, heads, maxima[:], 225); err != nil || n != 4 {
					b.Fatalf("count=%d error=%v", n, err)
				}
			}
		})
	}
}

func BenchmarkQKProbeHalf(b *testing.B) {
	const seq, heads, width = 512, 8, 64
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		b.Run(dt.String(), func(b *testing.B) {
			q := tensor.New(dt, tensor.Shape{seq, heads * width})
			k := tensor.New(dt, q.Shape())
			for i := range q.Numel() {
				q.SetF64(float64((i*37+3)%251-125)/64, i/(heads*width), i%(heads*width))
				k.SetF64(float64((i*53+7)%239-119)/64, i/(heads*width), i%(heads*width))
			}
			if _, err := nn.MaxAttentionLogits(q, k, heads, 0.125, true); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := nn.MaxAttentionLogits(q, k, heads, 0.125, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
