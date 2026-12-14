package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// upPoolCase is one forward op of the scripts/golden_upsample_pool.py fixture.
type upPoolCase struct {
	name string
	run  func(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error)
}

func upPoolCases() []upPoolCase {
	var cases []upPoolCase
	for _, mode := range []struct {
		name string
		mode backend.UpsampleMode
	}{{"nearest", backend.UpsampleNearest}, {"bilinear", backend.UpsampleBilinear}} {
		for _, hw := range [][2]int{{10, 14}, {7, 9}, {3, 4}, {5, 7}} {
			attrs := backend.UpsampleAttrs{OutH: hw[0], OutW: hw[1], Mode: mode.mode}
			cases = append(cases, upPoolCase{fmt.Sprintf("up_%s_%dx%d", mode.name, hw[0], hw[1]),
				func(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
					out, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{x}, attrs)
					if err != nil {
						return nil, err
					}
					return out[0], nil
				}})
		}
	}
	for _, ksp := range [][3]int{{3, 2, 1}, {2, 2, 1}, {3, 1, 1}, {2, 2, 0}} {
		k, s, p := ksp[0], ksp[1], ksp[2]
		maxPool := &nn.MaxPool2D{Kernel: k, Stride: s, Pad: p}
		avgPool := &nn.AvgPool2D{Kernel: k, Stride: s, Pad: p}
		cases = append(cases,
			upPoolCase{fmt.Sprintf("max_k%ds%dp%d", k, s, p), maxPool.Forward},
			upPoolCase{fmt.Sprintf("avg_k%ds%dp%d", k, s, p), avgPool.Forward})
	}
	return cases
}

// TestUpsamplePoolTorchParity checks the forward values and input gradients of
// nearest and bilinear resizing (up, down and identity sizes) and of padded max and
// average pooling against PyTorch in float64, on the CPU and reference backends.
// The two backends must also agree bit for bit.
func TestUpsamplePoolTorchParity(t *testing.T) {
	fix, err := npz.LoadFile("testdata/upsample_pool_torch.npz")
	if err != nil {
		t.Fatal(err)
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("cpu backend not registered")
	}
	cases := upPoolCases()
	if len(cases) != 16 {
		t.Fatalf("%d cases, want 16", len(cases))
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want, g, wantGrad := fix[tc.name], fix["g_"+tc.name], fix["dx_"+tc.name]
			if want == nil || g == nil || wantGrad == nil {
				t.Fatalf("fixture missing case %q", tc.name)
			}
			var outs [2]*tensor.Tensor
			for i, be := range []backend.Backend{cpu, backend.Reference()} {
				y, grad := upPoolForwardBackward(t, be, tc, fix["x"], g)
				cmpF64(t, string(be.Name())+" forward", y, want, 1e-12)
				cmpF64(t, string(be.Name())+" grad", grad, wantGrad, 1e-12)
				outs[i] = y
			}
			cs, rs := outs[0].Storage().F64(), outs[1].Storage().F64()
			for i := range cs {
				if math.Float64bits(cs[i]) != math.Float64bits(rs[i]) {
					t.Fatalf("cpu and ref differ at %d: %v vs %v", i, cs[i], rs[i])
				}
			}
		})
	}
}

func upPoolForwardBackward(t *testing.T, be backend.Backend, tc upPoolCase, x, g *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	t.Helper()
	tape := autograd.NewTapeOn(be)
	ctx := tape.Context()
	xc := ceCopy(x)
	y, err := tc.run(ctx, xc)
	if err != nil {
		t.Fatal(err)
	}
	prod, err := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{y, g}, nil)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := backend.Execute(ctx, backend.OpSum, prod, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(loss[0]); err != nil {
		t.Fatal(err)
	}
	grad := tape.Grad(xc)
	if grad == nil {
		t.Fatal("nil input gradient")
	}
	return y.Contiguous(), grad.Contiguous()
}

// TestUpsamplePoolFloat32 runs the float32 kernels against the float64 golden.
func TestUpsamplePoolFloat32(t *testing.T) {
	fix, err := npz.LoadFile("testdata/upsample_pool_torch.npz")
	if err != nil {
		t.Fatal(err)
	}
	x := fix["x"].Cast(tensor.F32)
	for _, tc := range upPoolCases() {
		y, err := tc.run(backend.NewContext(), x)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		cmpF64(t, tc.name, y.Cast(tensor.F64), fix[tc.name], 1e-5)
	}
}

func TestPoolPadLimit(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{1, 1, 6, 6})
	for _, pool := range []interface {
		Forward(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error)
	}{&nn.MaxPool2D{Kernel: 3, Pad: 2}, &nn.AvgPool2D{Kernel: 2, Pad: -1}} {
		if _, err := pool.Forward(backend.NewContext(), x); err == nil {
			t.Errorf("%T accepted an invalid pad", pool)
		}
	}
}

// TestFoldBatchNormMatchesTorch checks that a convolution with folded weights
// reproduces PyTorch's conv2d followed by eval-mode batch_norm.
func TestFoldBatchNormMatchesTorch(t *testing.T) {
	fix, err := npz.LoadFile("testdata/upsample_pool_torch.npz")
	if err != nil {
		t.Fatal(err)
	}
	w, b, err := nn.FoldBatchNorm(fix["bn_w"], fix["bn_b"], fix["bn_gamma"], fix["bn_beta"], fix["bn_mean"], fix["bn_var"], 1e-5)
	if err != nil {
		t.Fatal(err)
	}
	y, err := backend.Execute(backend.NewContext(), backend.OpConv2D, []*tensor.Tensor{fix["bn_x"], w, b}, backend.ConvAttrs{Pad: 1})
	if err != nil {
		t.Fatal(err)
	}
	cmpF64(t, "folded conv", y[0].Contiguous(), fix["bn_y"], 1e-12)
	badVar, err := fix["bn_var"].Reshape(tensor.Shape{2, 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := nn.FoldBatchNorm(fix["bn_w"], nil, fix["bn_gamma"], fix["bn_beta"], fix["bn_mean"], badVar, 1e-5); err == nil {
		t.Error("FoldBatchNorm accepted a mis-shaped variance")
	}
}

// TestUpsamplePoolNonFinite pins the two infinity cases PyTorch handles exactly:
// nearest resizing copies ±Inf instead of multiplying it by a zero weight, and a
// padded max-pool window whose only real element is −Inf still sends its gradient
// to that element rather than to the cropped-away padding.
func TestUpsamplePoolNonFinite(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, be := range []backend.Backend{cpu, backend.Reference()} {
		x := tensor.FromFloat64(tensor.Shape{1, 1, 1, 1}, []float64{math.Inf(1)})
		ctx := backend.NewContext().WithBackend(be)
		y, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{x}, backend.UpsampleAttrs{OutH: 2, OutW: 3})
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range y[0].Storage().F64() {
			if !math.IsInf(v, 1) {
				t.Fatalf("%s nearest output %d = %v, want +Inf", be.Name(), i, v)
			}
		}
	}
	tape := autograd.NewTape()
	x := tensor.FromFloat64(tensor.Shape{1, 1, 1, 1}, []float64{math.Inf(-1)})
	y, err := (&nn.MaxPool2D{Kernel: 3, Stride: 1, Pad: 1}).Forward(tape.Context(), x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := backend.Execute(tape.Context(), backend.OpSum, []*tensor.Tensor{y}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(loss[0]); err != nil {
		t.Fatal(err)
	}
	if g := tape.Grad(x).Storage().F64()[0]; g != 1 {
		t.Fatalf("gradient of the −Inf element = %v, want 1", g)
	}
}
