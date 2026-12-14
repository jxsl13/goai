package nlp

import (
	"slices"
	"testing"
)

func TestQwen35ConvolutionKeepsTapAndCheckpointOrder(t *testing.T) {
	for _, shape := range []struct {
		name              string
		rows, width, taps int
	}{
		{"single-row", 1, 8192, 4},
		{"batched", 4, 4096, 4},
		{"two-tap", 3, 73, 2},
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
			qwen35ConvolveRows(input, weights, window, out, saved, width, taps)
			for _, result := range []struct {
				name      string
				got, want []float32
			}{{"output", out, want}, {"window", window, wantWindow}, {"first-row checkpoint", saved, checkpoint}} {
				if !slices.Equal(result.got, result.want) {
					t.Fatalf("%s changed from the serial convolution", result.name)
				}
			}
		})
	}
}
