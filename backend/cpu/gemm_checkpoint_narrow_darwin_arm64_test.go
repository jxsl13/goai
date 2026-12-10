//go:build !goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCheckpointNarrowF32(t *testing.T) {
	for _, shape := range [][3]int{{2, 66, 68}, {4, 66, 1028}} {
		m, k, n := shape[0], shape[1], shape[2]
		// The activations have a nonzero offset and padded rows. The
		// checkpoint starts at an offset but has no gaps between its rows.
		a := gemmOffsetSubview(t, tensor.F32, m, k, 3)
		w := gemmOffsetSubview(t, tensor.F32, n, k, 0)
		b, err := w.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		a.SetF64(math.SmallestNonzeroFloat32, 0, k-1)
		a.SetF64(math.Copysign(0, -1), m-1, k-1)
		out := tensor.Full(tensor.F32, tensor.Shape{m, n}, 77)
		if !checkpointNarrowF32(a.Storage().F32()[a.Offset():], w.Storage().F32()[w.Offset():],
			out.Storage().F32(), m, k, n, a.Strides()[0], w.Strides()[0]) {
			t.Fatalf("shape %v did not use narrow kernel", shape)
		}
		checkMatmulViewBits(t, a, b)
		a.Storage().F32()[a.Offset()] = math.Float32frombits(0xffc00037)
		w.Storage().F32()[w.Offset()] = math.Float32frombits(0x7fc00192)
		checkMatmulViewBits(t, a, b)
	}
}
