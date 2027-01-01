package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func checkRestoredState(t *testing.T, got, want map[string]*tensor.Tensor) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal("state key count changed")
	}
	for k, x := range want {
		y := got[k]
		if y == nil || !y.Shape().Equal(x.Shape()) {
			t.Fatalf("missing or reshaped %q", k)
		}
		for i := range x.Numel() {
			idx := tensor.Unravel(i, x.Shape())
			if math.Float64bits(y.AtF64(idx...)) != math.Float64bits(x.AtF64(idx...)) {
				t.Fatalf("%s[%d] got %x want %x", k, i, y.AtF64(idx...), x.AtF64(idx...))
			}
		}
	}
}

func TestOptimizerStateCommit(t *testing.T) {
	for _, tc := range resumeOptimizers {
		t.Run(tc.name, func(t *testing.T) {
			ps := resumeParams()
			opt := tc.make(ps)
			if err := opt.Step(resumeGrad(ps, 0)); err != nil {
				t.Fatal(err)
			}
			before := opt.State()
			src := tc.make(resumeParams()).State()
			// Unknown keys are detected only after all valid copies are queued.
			src["unexpected"] = src["param_count"]
			if err := opt.LoadState(src); err == nil {
				t.Fatal("accepted extra key")
			}
			checkRestoredState(t, opt.State(), before)
			delete(src, "unexpected")
			for k, x := range src {
				src[k] = nil
				if err := opt.LoadState(src); err == nil {
					t.Fatalf("accepted nil %s", k)
				}
				checkRestoredState(t, opt.State(), before)
				src[k] = x
			}
			if err := opt.LoadState(src); err != nil {
				t.Fatal(err)
			}
			after := opt.State()
			checkRestoredState(t, after, src)
			for _, x := range src {
				for i := range x.Storage().F64() {
					x.Storage().F64()[i] = 17
				}
			}
			checkRestoredState(t, opt.State(), after)
		})
	}
}

func TestOptimizerStateRestoreViews(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F64, tensor.F32, tensor.F16, tensor.BF16} {
		for _, shape := range []tensor.Shape{{257, 1031}, {3, 5, 7}} {
			raw := tensor.New(dt, append(tensor.Shape{shape[0] + 2}, shape[1:]...))
			dense, err := raw.Slice(0, 1, shape[0]+1)
			if err != nil {
				t.Fatal(err)
			}
			swapped := shape.Clone()
			swapped[0], swapped[1] = swapped[1], swapped[0]
			view, err := tensor.New(dt, swapped).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for i := range dense.Numel() {
				idx := tensor.Unravel(i, shape)
				x := float64(i%239-119) / 1024
				switch i {
				case 0:
					x = math.Copysign(0, -1)
				case 65:
					x = math.Float64frombits(0x7ff8123400000000)
				case 84:
					x = math.Inf(-1)
				}
				dense.SetF64(x, idx...)
				view.SetF64(-x, idx...)
			}
			opt := nn.NewAdamW([]*tensor.Tensor{tensor.New(tensor.F32, shape)}, .001, .01)
			st := opt.State()
			st["m/0"], st["v/0"] = dense, view
			if err := opt.LoadState(st); err != nil {
				t.Fatal(err)
			}
			checkRestoredState(t, opt.State(), st)
		}
	}
}

func TestOptimizerStateGroupedRestore(t *testing.T) {
	ps := make([]*tensor.Tensor, 8)
	for i := range ps {
		ps[i] = tensor.New(tensor.BF16, tensor.Shape{128, 256})
	}
	opt := nn.NewAdamW(ps, .001, .01)
	st := opt.State()
	n := 1
	for k, x := range st {
		if k == "param_count" {
			continue
		}
		for j := range x.Storage().F64() {
			x.Storage().F64()[j] = float64(n + j)
		}
		n++
	}
	if err := opt.LoadState(st); err != nil {
		t.Fatal(err)
	}
	checkRestoredState(t, opt.State(), st)
}
