//go:build darwin && cgo && arm64 && goexperiment.simd

package accel_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/cpu/internal/accel"
)

func ExampleSGEMMViews() {
	a := []float32{1, 2}
	weights := []float32{3, 4, 0, 5, 6, 0} // two output rows padded to a stride of three
	dst := make([]float32, 2)
	finite := accel.SGEMMViews(a, weights, dst, 1, 2, 2, 2, 3, false, true)
	fmt.Println(finite, dst)
	// Output: true [11 17]
}

func TestSGEMVCheckpointOutputView(t *testing.T) {
	a := []float32{1, 2, 99, 4, -1, 99}
	b := []float32{3, 4, 99, -2, 5, 99}
	out := []float32{99, 99, 99, 99, 99, 99, 99, 99}
	if !accel.SGEMVCheckpoint(a, b, out[1:], 2, 2, 2, 3, 3, 4, accel.HasThreadMode()) {
		t.Fatal("declined a finite output view")
	}
	want := []float32{99, 11, 8, 99, 99, 8, -13, 99}
	if !slices.Equal(out, want) {
		t.Fatalf("output = %v, want %v", out, want)
	}
	b[3] = float32(math.NaN())
	if accel.SGEMVCheckpoint(a, b, out[1:], 2, 2, 2, 3, 3, 4, false) {
		t.Fatal("accepted a nonfinite result")
	}
}
