//go:build darwin && cgo && arm64 && goexperiment.simd

package accel_test

import (
	"fmt"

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
