//go:build darwin && cgo

package metal

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/simd"
)

func TestResidentTopPAmbiguousCutoffUsesExactSum(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	logits := make([]float32, 2048)
	logits[1] = -.7
	for i := range logits[2:] {
		logits[i+2] = -8.04
	}
	buffer, err := NewDeviceBufferF32(logits)
	if err != nil {
		t.Fatal(err)
	}
	defer buffer.Release()
	exact := simd.ExpSumScaledF32Exact(logits, 1, 0)
	p := 1 / exact
	indices, values := make([]int32, samplingCandidateLimit), make([]float32, samplingCandidateLimit)
	if count, _ := buffer.boundedNucleus(len(logits), 1, p, 0, indices, values); count != 0 {
		t.Fatal("certified an ambiguous cutoff")
	}
	count, peak, sum, err := buffer.TopPInto(len(logits), 1, p, indices, values)
	if err != nil || count == 0 || peak != 0 || sum != exact {
		t.Fatalf("exact fallback returned candidates=%d peak=%g sum=%g want sum=%g error=%v", count, peak, sum, exact, err)
	}
}

func TestAdjustedTopKBlockScan(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	// Leave a scalar remainder after six full SIMD blocks.
	const n = 99
	scores := make([]float32, n)
	counts := make([]int32, n)
	buf, err := NewDeviceBufferF32(scores)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	ids, values := make([]int32, 1), make([]float64, 1)
	check := func(frequency float64, want int32, score float64) {
		t.Helper()
		if err := buf.UploadF32(scores); err != nil {
			t.Fatal(err)
		}
		ok, err := buf.AdjustedTopKRowInto(0, n, counts, nil, nil, 1, frequency, 0, ids, values)
		if err != nil || !ok || ids[0] != want || values[0] != score {
			t.Fatalf("got %v %v, used=%v err=%v, want %d %g", ids, values, ok, err, want, score)
		}
	}
	// The heap cutoff rounds up to 1 in float32. An equal float lane
	// still beats the original float64 value, even after skipped blocks.
	scores[0], counts[0], scores[62] = 1, 1, 1
	check(0x1p-30, 62, 1)
	check(0, 0, 1)
	counts[0] = 0
	counts[78] = 3
	check(-.5, 78, 1.5)
	scores[98] = 2
	check(-.5, 98, 2)
	scores[39] = float32(math.NaN())
	if err := buf.UploadF32(scores); err != nil {
		t.Fatal(err)
	}
	if ok, err := buf.AdjustedTopKRowInto(0, n, counts, nil, nil, 1, 0, 0, ids, values); err != nil || ok {
		t.Fatalf("NaN in skipped block: used=%v, err=%v", ok, err)
	}
}

func TestAdjustedTopKRowBounds(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	buf, err := NewDeviceBufferF32([]float32{7, 0, 1, 2, 9, 3, 11})
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	counts := []int32{0, 1, 0}
	ids, values := make([]int32, 1), make([]float64, 1)
	for _, row := range []int{-1, 2, math.MaxInt} {
		if ok, err := buf.AdjustedTopKRowInto(row, 3, counts, nil, nil, 1, 1, 0, ids, values); err == nil || ok {
			t.Fatalf("accepted row %d", row)
		}
	}
	if ok, err := buf.AdjustedTopKRowInto(1, 3, counts, nil, nil, 1, 1, 0, ids, values); err != nil || !ok || ids[0] != 1 || values[0] != 8 {
		t.Fatalf("row 1: %v %v %v %v", ok, err, ids, values)
	}
}

func TestAdjustedTopKSparseBias(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const n = 99
	scores := make([]float32, n)
	scores[0], scores[63], scores[98] = 10, -1, 1
	buf, err := NewDeviceBufferF32(scores)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	counts := make([]int32, n)
	counts[63] = 2
	ids, values := make([]int32, 2), make([]float64, 2)
	selectRow := func(tokens []uint32, bias []float32) (bool, error) {
		return buf.AdjustedTopKRowInto(0, n, counts, tokens, bias, 2, .25, .5, ids, values)
	}
	// Bias flips the sign before repetition scaling. The last token wins by
	// less than a float32 ULP after both history penalties.
	ok, err := selectRow([]uint32{0, 63, 98}, []float32{float32(math.Inf(-1)), 5, 0x1p-30})
	if !ok || err != nil || ids[0] != 98 || ids[1] != 63 || values[0] != 1+0x1p-30 || values[1] != 1 {
		t.Fatalf("IDs %v scores %v used=%v err=%v", ids, values, ok, err)
	}
	for _, tokens := range [][]uint32{{0}, {3, 3}, {4, 3}, {1, n}} {
		if ok, err := selectRow(tokens, []float32{1, 1}); ok || err == nil {
			t.Fatalf("accepted invalid bias IDs %v", tokens)
		}
	}
}
