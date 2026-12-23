package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestQwen35ConvolutionKeepsTapAndCheckpointOrder(t *testing.T) {
	for _, shape := range []struct {
		name              string
		rows, width, taps int
		largeActivation   bool
	}{
		{"single-row", 1, 8192, 4, false},
		{"batched", 4, 4096, 4, false},
		{"ragged-with-large-activation", 3, 73, 4, true},
		{"two-tap", 3, 73, 2, false},
	} {
		t.Run(shape.name, func(t *testing.T) {
			rows, width, taps := shape.rows, shape.width, shape.taps
			data := make([]float32, rows*(width+5))
			weights, window := make([]float32, width*taps), make([]float32, width*(taps-1))
			for i := range data {
				data[i] = float32((i*71)%251-125) / 123
			}
			for i := range weights {
				weights[i] = float32((i*19)%63-31) / 61
			}
			for i := range window {
				window[i] = float32((i*13)%127-63) / 71
			}
			if shape.largeActivation {
				// Leave an exact SIMD prefix before forcing the scalar tail.
				data[17], weights[17*taps+taps-1] = 1024, 1
			}
			input := qwen35PackedPair(data, width, 5)
			wantWindow := slices.Clone(window)
			want, checkpoint := make([]float32, rows*width), make([]float32, len(window))
			for row := range rows {
				qkv, _ := input.row(row)
				for ch := range width {
					w := weights[ch*taps:][:taps]
					sum := w[taps-1] * qkv[ch]
					for tap := range taps - 1 {
						sum += w[tap] * wantWindow[tap*width+ch]
					}
					want[row*width+ch] = silu32(sum)
				}
				copy(wantWindow, wantWindow[width:])
				copy(wantWindow[(taps-2)*width:], qkv)
				if row == 0 {
					copy(checkpoint, wantWindow)
				}
			}
			out, saved := make([]float32, len(want)), make([]float32, len(checkpoint))
			// Exercise nonzero offsets and a ragged final range.
			for first := 0; first < width; first += 257 {
				qwen35ConvolveRange(input, weights, window, out, saved, width, taps, first, min(first+257, width))
			}
			for _, result := range []struct {
				name      string
				got, want []float32
			}{{"output", out, want}, {"window", window, wantWindow}, {"first-row checkpoint", saved, checkpoint}} {
				if !slices.EqualFunc(result.got, result.want, func(a, b float32) bool {
					return math.Float32bits(a) == math.Float32bits(b)
				}) {
					t.Fatalf("%s changed from the serial convolution", result.name)
				}
			}
		})
	}
}

func TestQwen35GateKeepsSigmoidRounding(t *testing.T) {
	gate := []float32{-1.25, 3.125, -17.58, 0.125, 1024, -1024, -0.75, 0.25, 0.5}
	out := []float32{0.25, -0.875, 2.25, 1.5, 0.625, -0.25, 0.25, -0.5, 0.25}
	want := slices.Clone(out)
	for i, value := range gate {
		want[i] *= silu32(value)
	}
	qwen35ApplyGate(out, gate)
	for i, value := range out {
		if math.Float32bits(value) != math.Float32bits(want[i]) {
			t.Fatalf("gate result %d = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(want[i]))
		}
	}
}
