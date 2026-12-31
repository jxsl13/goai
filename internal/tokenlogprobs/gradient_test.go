package tokenlogprobs

import (
	"math"
	"testing"
)

func TestGradientBatch(t *testing.T) {
	checkBatch[float32](t)
	checkBatch[float64](t)
}

func checkBatch[T float32 | float64](t *testing.T) {
	t.Helper()
	for _, width := range []int{1, 17, 255, 256, 257, 4096, 32001} {
		for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 8, 11, 16} {
			var batch GradientBatch[T]
			got, want := make([]T, rows*width), make([]T, rows*width)
			for i := range rows {
				row := make([]T, width)
				out := got[i*width:][:width]
				ref := want[i*width:][:width]
				var sum float64
				for j := range row {
					row[j] = T(-float64(j*71%239) / 27)
					if j%13 == 3 {
						row[j] = T(math.Inf(-1))
					}
					out[j] = T(math.Exp(float64(row[j])))
					sum += float64(out[j])
				}
				first := 0
				if i%2 != 0 {
					first = width - 1
					row[first] = 1
					sum -= float64(out[first])
					out[first] = T(math.Exp(1))
					sum += float64(out[first])
				}
				peak := Peak[T]{Value: row[first], index: first}
				if i%3 == 0 {
					peak.index = -1
				}
				target := []int{0, 0, width - 1, width - 1, width / 2, width / 2, width / 2, width / 2, width - 1, 0, width / 3, width / 4}[i%12]
				cot := T([]float64{0, math.Copysign(0, -1), -0.7, 1.3, 1e-30, -2, 0.5, -1.25, 4}[i%9])
				// Original scalar gather, rounded multiply, and left-to-right correction.
				factor := T(-float64(cot) / float64(T(sum)))
				var correction T
				for j, e := range out {
					var gathered T
					if j == target {
						gathered += cot
					}
					ref[j] = gathered + T(e*factor)
					correction -= ref[j]
				}
				ref[first] += correction
				batch.Add(out, row, peak, target, cot, sum)
			}
			batch.Flush()
			for j, v := range got {
				if math.Float64bits(float64(v)) != math.Float64bits(float64(want[j])) {
					t.Fatalf("%T rows=%d width=%d index=%d got %g want %g", v, rows, width, j, v, want[j])
				}
			}
		}
	}
}
