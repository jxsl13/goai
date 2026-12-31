package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestRetentionScan(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	ref := ctx.WithBackend(backend.Reference())
	for _, size := range [][3]int{{128, 1, 1}, {128, 64, 64}, {129, 8, 16}, {257, 17, 29}, {259, 32, 13}, {513, 16, 8}} {
		l, k, v := size[0], size[1], size[2]
		matrix := func(width, period int) *tensor.Tensor {
			buf := tensor.Full(tensor.F32, tensor.Shape{l, width + 3}, math.NaN())
			x, err := buf.Slice(1, 1, width+1)
			if err != nil {
				t.Fatal(err)
			}
			for i := range x.Numel() {
				x.SetF64(float64(i*71%period-period/2)/512, i/width, i%width)
			}
			return x
		}
		in := []*tensor.Tensor{matrix(k, 251), matrix(k, 239), matrix(v, 233), matrix(v, 227)}
		for _, gamma := range []float64{0, 0.5, 0.96875, 0.99997, 1} {
			if !retentionScanEligible(l, k, v, gamma, in[0].Contiguous(), in[1].Contiguous(), in[2].Contiguous(), in[3].Contiguous()) {
				t.Fatalf("missed scan %v", size)
			}
			for _, op := range []backend.Op{backend.OpRetention, backend.OpRetentionBackward} {
				args := in
				if op == backend.OpRetention {
					args = in[:3]
				}
				a := backend.RetentionAttrs{Gamma: gamma}
				got, err := backend.Execute(ctx, op, args, a)
				if err != nil {
					t.Fatal(err)
				}
				want, err := backend.Execute(ref, op, args, a)
				if err != nil {
					t.Fatal(err)
				}
				for j, x := range got {
					for i, z := range x.Storage().F32() {
						target := float64(want[j].Storage().F32()[i])
						if !(math.Abs(float64(z)-target) <= 5e-5*math.Max(1, math.Abs(target))) {
							t.Fatalf("%v gamma=%g %v output %d[%d] got %g want %g", size, gamma, op, j, i, z, target)
						}
					}
				}
			}
		}
	}
}

func TestRetentionScanGuards(t *testing.T) {
	for _, size := range [][3]int{{127, 16, 16}, {128, 256, 256}, {128, 0, 8}, {512, 16, 0}, {512, 8, 4097}} {
		if retentionScanEligible(size[0], size[1], size[2], 0.7) {
			t.Fatalf("accepted %v", size)
		}
	}
	x := tensor.New(tensor.F32, tensor.Shape{128, 16})
	for _, bad := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		x.SetF64(bad, 127, 15)
		if retentionScanEligible(128, 16, 16, 0.9, x) {
			t.Fatal("accepted nonfinite logit")
		}
	}
	ctx := backend.NewContext().WithBackend(std)
	v := tensor.New(tensor.F32, tensor.Shape{127, 16})
	if _, err := backend.Execute(ctx, backend.OpRetentionBackward, []*tensor.Tensor{x, x, v, x}, nil); err == nil {
		t.Fatal("accepted missing value row")
	}
}

func TestRetentionScanColumns(t *testing.T) {
	// Odd pitches, a nonzero column offset, and a partial final time block.
	const kd, vd, col = 22, 13, 3
	for _, l := range []int{128, 129, 255, 256, 257, 1025} {
		matrix := func(size, period int) []float32 {
			x := make([]float32, size)
			for i := range x {
				x[i] = float32(i*53%period-period/2) / 57
			}
			return x
		}
		q, k, v := matrix(l*kd, 199), matrix(l*kd, 127), matrix(l*vd, 257)
		for _, reverse := range []bool{false, true} {
			start, step := 0, 1
			if reverse {
				start, step = l-1, -1
			}
			got, want := make([]float32, l*vd), make([]float32, l*vd)
			state := make([]float64, 8*kd)
			retentionPortable(q, k, v, want, l, kd, vd, col, start, step, 0.983, state)
			// Retention must clear pooled state left by a previous column.
			retentionColumns(q, k, v, got, l, kd, vd, col, 0.983, reverse, state)
			for i, x := range got {
				if math.Float32bits(x) != math.Float32bits(want[i]) {
					t.Fatalf("rows=%d reverse=%t at %d got %x want %x", l, reverse, i, x, want[i])
				}
			}
		}
	}
}
