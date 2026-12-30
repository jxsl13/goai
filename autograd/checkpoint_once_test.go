package autograd_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestCheckpointRequestedGradients(t *testing.T) {
	in := checkpointFixture(43, 32, 19)
	cot := tensor.New(tensor.F32, tensor.Shape{19, 32})
	for i := range cot.Storage().F32() {
		cot.Storage().F32()[i] = float32(i%43-21) / 32
	}
	for _, mode := range []string{"plain", "whole", "split"} {
		full := autograd.NewTapeOn(backend.Reference())
		y, err := runCheckpointBlock(full, mode, in)
		if err != nil {
			t.Fatal(err)
		}
		if err = full.BackwardGrad(y[0], cot); err != nil {
			t.Fatal(err)
		}
		for _, slots := range [][]int{{3, 4}, {2, 3, 4}, {0}, {0, 2, 3, 4}, {1}, {3}, {4}} {
			t.Run(fmt.Sprintf("%s/%v", mode, slots), func(t *testing.T) {
				counter := &countingEmbed{Backend: backend.Reference()}
				tape := autograd.NewTapeOn(counter)
				result, err := runCheckpointBlock(tape, mode, in)
				if err != nil {
					t.Fatal(err)
				}
				var keep []*tensor.Tensor
				wantScatter := 0
				for _, slot := range slots {
					keep = append(keep, in[slot])
					if slot == 0 {
						wantScatter = 1
					}
				}
				if err = tape.BackwardOnceGrad(result[0], cot, keep); err != nil {
					t.Fatal(err)
				}
				if counter.scatters != wantScatter || tape.Len() != 0 {
					t.Fatalf("scatter count %d want %d, remaining nodes %d", counter.scatters, wantScatter, tape.Len())
				}
				for j, x := range in {
					requested := false
					for _, k := range slots {
						requested = requested || k == j
					}
					got, want := tape.Grad(x), full.Grad(x)
					if !requested || want == nil {
						if got != nil {
							t.Fatalf("unexpected gradient at slot %d", j)
						}
						continue
					}
					if got == nil || !got.Shape().Equal(want.Shape()) {
						t.Fatalf("missing or misshaped gradient at slot %d", j)
					}
					for i, v := range got.Storage().F32() {
						if math.Float32bits(v) != math.Float32bits(want.Storage().F32()[i]) {
							t.Fatalf("slot %d at %d got %g want %g", j, i, v, want.Storage().F32()[i])
						}
					}
				}
			})
		}
	}
}

func TestCheckpointFrozenReplay(t *testing.T) {
	for _, mode := range []string{"frozen", "ancestor", "hook", "anomaly", "full"} {
		t.Run(mode, func(t *testing.T) {
			b := &countingMatMul{Backend: backend.Default()}
			var opts []autograd.TapeOption
			if mode == "anomaly" {
				opts = append(opts, autograd.WithAnomalyDetection())
			}
			tape := autograd.NewTapeOn(b, opts...)
			ctx := tape.Context()
			x := tensor.Full(tensor.F64, tensor.Shape{1, 1}, 2)
			w := tensor.Full(tensor.F64, x.Shape(), 3)
			gain := tensor.Full(tensor.F64, x.Shape(), 5)
			h := mustExec(t, ctx, backend.OpNeg, x)
			out, err := autograd.Checkpoint(tape, func(c *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
				return backend.Execute(c, backend.OpMatMul, in, nil)
			}, h, w)
			if err != nil {
				t.Fatal(err)
			}
			// Mul sends a nonzero cotangent to the checkpoint even for frozen inputs.
			y := mustExec(t, ctx, backend.OpMul, out[0], gain)
			inputs := []*tensor.Tensor{gain}
			products := 4 // initial forward, replay and two backward products
			fired := false
			switch mode {
			case "frozen":
				products = 1
			case "ancestor":
				inputs = append(inputs, x)
				products = 3
			case "hook":
				tape.RegisterGradHook(w, func(g *tensor.Tensor) *tensor.Tensor { fired = true; return g })
			}
			if mode == "full" {
				err = tape.Backward(y)
			} else {
				err = tape.BackwardOnce(y, inputs)
			}
			if err != nil {
				t.Fatal(err)
			}
			if b.calls != products {
				t.Fatalf("got %d products want %d", b.calls, products)
			}
			if mode == "hook" && !fired {
				t.Fatal("skipped hook")
			}
			if tape.Grad(gain).AtF64(0, 0) != -6 {
				t.Fatal("lost gain gradient")
			}
			if mode == "ancestor" && tape.Grad(x).AtF64(0, 0) != -15 {
				t.Fatal("lost trainable ancestor")
			}
		})
	}
}

func TestFrozenCheckpointReportsAnomaly(t *testing.T) {
	tape := autograd.NewTape(autograd.WithAnomalyDetection())
	x := tensor.Zeros(tensor.F64, tensor.Shape{2})
	gain := tensor.Ones(tensor.F64, x.Shape())
	out, err := autograd.Checkpoint(tape, func(c *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
		h, err := backend.Execute(c, backend.OpLog, in, nil)
		if err != nil {
			return nil, err
		}
		return backend.Execute(c, backend.OpExp, h, nil)
	}, x)
	if err != nil {
		t.Fatal(err)
	}
	y := mustExec(t, tape.Context(), backend.OpMul, out[0], gain)
	if tape.Err() != nil {
		t.Fatal("anomaly should be inside the segment")
	}
	if err = tape.BackwardOnce(y, []*tensor.Tensor{gain}); err == nil {
		t.Fatal("missed log(0) during replay")
	}
	if tape.Grad(gain) != nil || tape.Len() != 0 {
		t.Fatal("failed walk retained state")
	}
}

func TestCheckpointBroadcastResidual(t *testing.T) {
	for _, left := range []bool{false, true} {
		tape := autograd.NewTape()
		x := tensor.Ones(tensor.F64, tensor.Shape{2, 3})
		bias := tensor.Ones(tensor.F64, tensor.Shape{3})
		a, b := x, bias
		if left {
			a, b = b, a
		}
		outs, err := autograd.Checkpoint(tape, func(c *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
			return backend.Execute(c, backend.OpAdd, in, nil)
		}, a, b)
		if err != nil {
			t.Fatal(err)
		}
		g := tensor.FromFloat64(x.Shape(), []float64{1, 2, 3, 4, 5, 6})
		if err = tape.BackwardOnceGrad(outs[0], g, []*tensor.Tensor{bias}); err != nil {
			t.Fatal(err)
		}
		for i, want := range []float64{5, 7, 9} {
			if tape.Grad(bias).AtF64(i) != want {
				t.Fatal("broadcast gradient mismatch")
			}
		}
	}
}

func TestCheckpointIA3OrderedGradients(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, width := range []int{7, 65, 4099} {
			t.Run(fmt.Sprintf("%v/%d", dt, width), func(t *testing.T) {
				const rows = 17
				source := tensor.New(dt, tensor.Shape{width, rows})
				x, err := source.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				scale := tensor.New(dt, tensor.Shape{width})
				cot := tensor.New(dt, x.Shape())
				wantX, wantScale := tensor.New(dt, x.Shape()), tensor.New(dt, scale.Shape())
				for j := range width {
					scale.SetF64(float64(j%41-20)/16, j)
					var sum float64
					for i := range rows {
						v := float64((j*23+i*59)%157-78) / 64
						g := float64((i*71+j*7)%197-98) / 32
						switch i {
						case 0:
							v, g = 1<<27, 1<<27
						case 2:
							v, g = 1<<27, -1<<27
						}
						x.SetF64(v, i, j)
						cot.SetF64(g, i, j)
						wantX.SetF64(g*scale.AtF64(j), i, j)
						sum += g * v
					}
					wantScale.SetF64(sum, j)
				}
				for _, inputs := range [][]*tensor.Tensor{{scale}, {x}, {x, scale}} {
					tape := autograd.NewTape()
					y, err := autograd.Checkpoint(tape, checkpointIA3, x, scale)
					if err != nil {
						t.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y[0], cot, inputs); err != nil {
						t.Fatal(err)
					}
					for _, p := range inputs {
						got, want := tape.Grad(p), wantX
						if p == scale {
							want = wantScale
						}
						if got == nil {
							t.Fatal("missing gradient")
						}
						for k := range got.Numel() {
							idx := tensor.Unravel(k, got.Shape())
							a, b := got.AtF64(idx...), want.AtF64(idx...)
							if math.Float64bits(a) != math.Float64bits(b) {
								t.Fatalf("gradient %v got %.17g want %.17g", idx, a, b)
							}
						}
					}
				}
			})
		}
	}
}
