package backend

import (
	"errors"
	"maps"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// spyBackend records which ops actually ran on it, so a routing test can prove an
// override re-pointed dispatch here (rather than inferring it from results). It
// serves matmul/add at f64 with a real-enough kernel: element-wise identity is
// sufficient for routing-parity because the parity we assert is "the SAME kernel
// value flows regardless of which backend Execute selected".
type spyBackend struct {
	name Name
	ran  []Op
	kern Kernel
}

func (s *spyBackend) Name() Name            { return s.name }
func (s *spyBackend) Device() tensor.Device { return tensor.CPU() }
func (s *spyBackend) Synchronize() error    { return nil }
func (s *spyBackend) Kernel(op Op, dt tensor.Dtype) (Kernel, bool) {
	if s.kern == nil || dt != tensor.F64 {
		return nil, false
	}
	if op != OpMatMul && op != OpAdd {
		return nil, false
	}
	rec := func(ctx *Context, in []*tensor.Tensor, at Attrs) ([]*tensor.Tensor, error) {
		s.ran = append(s.ran, op)
		return s.kern(ctx, in, at)
	}
	return rec, true
}

// scaleKernel writes 2*x element-wise — a deterministic, backend-independent
// transform so routing-parity can compare bit values across backends.
func scaleKernel(_ *Context, in []*tensor.Tensor, _ Attrs) ([]*tensor.Tensor, error) {
	x := in[0]
	out := tensor.New(tensor.F64, x.Shape())
	xf := x.Storage().F64()
	of := out.Storage().F64()
	for i := range xf {
		of[i] = 2 * xf[i]
	}
	return []*tensor.Tensor{out}, nil
}

func newRoutingCtx(active Backend) *Context {
	return &Context{Backend: active}
}

// TestRoutingParity (§V16-2): with ctx.Backend = one backend, an override that
// routes OpMatMul to a DIFFERENT registered backend makes the op run there, and
// the RESULT is bit-identical to running it on either backend directly (same
// kernel value). The spy proves the override took effect.
func TestRoutingParity(t *testing.T) {
	home := &spyBackend{name: "route-home", kern: scaleKernel}
	target := &spyBackend{name: "route-target", kern: scaleKernel}
	Register(home)
	Register(target)

	x := tensor.FromFloat64(tensor.Shape{3}, []float64{1, 2, 3})

	// baseline: no override, runs on home.
	base := newRoutingCtx(home)
	bout, err := Execute(base, OpMatMul, []*tensor.Tensor{x}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(home.ran) != 1 || home.ran[0] != OpMatMul {
		t.Fatalf("baseline should run on home, home.ran=%v", home.ran)
	}
	if len(target.ran) != 0 {
		t.Fatalf("baseline must not touch target, target.ran=%v", target.ran)
	}

	// routed: same home backend, override sends OpMatMul to target.
	routed := newRoutingCtx(home).WithOpBackend(OpMatMul, target.Name())
	rout, err := Execute(routed, OpMatMul, []*tensor.Tensor{x}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(target.ran) != 1 || target.ran[0] != OpMatMul {
		t.Fatalf("override must run OpMatMul on target, target.ran=%v", target.ran)
	}
	// home must not have run the routed op (still just its one baseline run).
	if len(home.ran) != 1 {
		t.Fatalf("override must NOT run OpMatMul on home, home.ran=%v", home.ran)
	}

	// parity: bit-identical results (§V3/§V11 — exact for f64).
	bf, rf := bout[0].Storage().F64(), rout[0].Storage().F64()
	for i := range bf {
		if bf[i] != rf[i] {
			t.Errorf("routing parity mismatch at %d: home=%v target=%v", i, bf[i], rf[i])
		}
	}
}

// TestRoutingFunctionalFallback (§V16-3): routing an op to a backend that lacks
// that kernel must NOT crash and must still produce a correct result — the
// override is ignored and Execute falls through to the normal resolution/fallback
// chain (§I4).
func TestRoutingFunctionalFallback(t *testing.T) {
	home := &spyBackend{name: "fb-home", kern: scaleKernel}
	Register(home)

	x := tensor.FromFloat64(tensor.Shape{2}, []float64{4, 5})

	// route OpMatMul to the reference mock, which does NOT serve OpMatMul.
	ctx := newRoutingCtx(home).WithOpBackend(OpMatMul, refMock.Name())
	out, err := Execute(ctx, OpMatMul, []*tensor.Tensor{x}, nil)
	if err != nil {
		t.Fatalf("routing to a backend lacking the kernel must still succeed: %v", err)
	}
	// the override was ignored, so home ran it — correct result.
	if len(home.ran) != 1 || home.ran[0] != OpMatMul {
		t.Fatalf("unsupported override should fall through to home, home.ran=%v", home.ran)
	}
	of := out[0].Storage().F64()
	if of[0] != 8 || of[1] != 10 {
		t.Errorf("fallback result wrong: got %v, want [8 10]", of)
	}

	// route to a name that is not registered at all → also a no-op, no crash.
	ctx2 := newRoutingCtx(home).WithOpBackend(OpMatMul, "no-such-backend")
	if _, err := Execute(ctx2, OpMatMul, []*tensor.Tensor{x}, nil); err != nil {
		t.Fatalf("routing to an unregistered backend must fall through, got: %v", err)
	}
}

// TestRoutingCopyOnWrite (§V16-4): WithOpBackend/WithLayerBackend are
// copy-on-write — two contexts derived from the same base never interfere — and a
// routing override survives WithRecorder/WithBackend.
func TestRoutingCopyOnWrite(t *testing.T) {
	home := &spyBackend{name: "cow-home", kern: scaleKernel}
	target := &spyBackend{name: "cow-target", kern: scaleKernel}
	Register(home)
	Register(target)

	base := newRoutingCtx(home)
	a := base.WithOpBackend(OpMatMul, target.Name())
	b := base.WithOpBackend(OpAdd, target.Name())

	// base is untouched (no overrides leaked into it).
	if base.opBackends != nil {
		t.Errorf("base ctx map must stay nil, got %v", base.opBackends)
	}
	// a and b do not see each other's override.
	if _, ok := a.opBackends[OpAdd]; ok {
		t.Errorf("a must not see b's OpAdd override")
	}
	if _, ok := b.opBackends[OpMatMul]; ok {
		t.Errorf("b must not see a's OpMatMul override")
	}
	if n, ok := a.opBackends[OpMatMul]; !ok || n != target.Name() {
		t.Errorf("a must route OpMatMul to target, got %v/%v", n, ok)
	}

	// preservation: override survives WithRecorder and WithBackend copies.
	rec := &capRecorder{}
	derived := a.WithRecorder(rec).WithBackend(home)
	if n, ok := derived.opBackends[OpMatMul]; !ok || n != target.Name() {
		t.Errorf("override must survive WithRecorder/WithBackend, got %v/%v", n, ok)
	}
	// and it still routes: OpMatMul on derived runs on target.
	x := tensor.FromFloat64(tensor.Shape{1}, []float64{7})
	if _, err := Execute(derived, OpMatMul, []*tensor.Tensor{x}, nil); err != nil {
		t.Fatal(err)
	}
	if len(target.ran) == 0 || target.ran[len(target.ran)-1] != OpMatMul {
		t.Errorf("preserved override must still route to target, target.ran=%v", target.ran)
	}

	// WithLayerBackend routes a group in one step, also copy-on-write.
	layer := base.WithLayerBackend(target.Name(), OpMatMul, OpAdd)
	if layer.opBackends[OpMatMul] != target.Name() || layer.opBackends[OpAdd] != target.Name() {
		t.Errorf("WithLayerBackend must route every listed op, got %v", layer.opBackends)
	}
	if base.opBackends != nil {
		t.Errorf("WithLayerBackend must not mutate base, got %v", base.opBackends)
	}
}

type observingBackend struct {
	*spyBackend
	before func(Backend, Op, []*tensor.Tensor, Attrs)
}

func (s *observingBackend) BeforeRoutedKernel(dst Backend, op Op, inputs []*tensor.Tensor, attrs Attrs) {
	s.before(dst, op, inputs, attrs)
}

func registerRouteBackends(t *testing.T, backends ...Backend) {
	t.Helper()
	for _, b := range backends {
		Register(b)
	}
	t.Cleanup(func() {
		regMu.Lock()
		defer regMu.Unlock()
		tables := maps.Clone(*registeredDispatchTables.Load())
		for _, b := range backends {
			delete(registry, b.Name())
			delete(tables, b.Name())
		}
		registeredDispatchTables.Store(&tables)
		registryGeneration.Add(1)
	})
}

func TestRoutingObserverRunsBeforeExplicitKernel(t *testing.T) {
	target := &spyBackend{name: "observed-route-target", kern: scaleKernel}
	missing := &spyBackend{name: "observed-route-missing"}
	home := &observingBackend{spyBackend: &spyBackend{name: "observed-route-home", kern: scaleKernel}}
	registerRouteBackends(t, home, target, missing)
	x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
	inputs := []*tensor.Tensor{x}
	observed := 0
	home.before = func(dst Backend, op Op, in []*tensor.Tensor, attrs Attrs) {
		if dst != target || op != OpAdd || len(in) != 1 || in[0] != x || attrs != nil || len(target.ran) != observed {
			t.Fatalf("unexpected route to %v for %v", dst.Name(), op)
		}
		observed++
	}
	ctx := newRoutingCtx(home)
	for _, c := range []*Context{ctx, ctx.WithOpBackend(OpAdd, home.Name()), ctx.WithOpBackend(OpAdd, missing.Name()), ctx.WithOpBackend(OpAdd, "absent-route-target")} {
		if _, err := Execute(c, OpAdd, inputs, nil); err != nil {
			t.Fatal(err)
		}
	}
	if observed != 0 {
		t.Fatal("observed an operation which ran on the home backend")
	}
	routed := ctx.WithOpBackend(OpAdd, target.Name())
	out, err := Execute(routed, OpAdd, inputs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err = ExecuteInto(routed, OpAdd, inputs, out, nil); err != nil {
		t.Fatal(err)
	}
	if observed != 2 || len(target.ran) != 2 || out[0].AtF64(0) != 4 {
		t.Fatalf("observed %d calls, target ran %d", observed, len(target.ran))
	}
}

type outputRouteProbe struct {
	*spyBackend
	into IntoKernel
}

func (b *outputRouteProbe) IntoKernel(op Op, dt tensor.Dtype) (IntoKernel, bool) {
	return b.into, b.into != nil && op == OpAdd && dt == tensor.F64
}

func TestExecuteIntoUsesUnregisteredBackendKernel(t *testing.T) {
	target := &outputRouteProbe{spyBackend: &spyBackend{name: "unregistered-into", kern: scaleKernel}}
	x := tensor.FromFloat64(tensor.Shape{2}, []float64{2, 3})
	out, err := x.Reshape(x.Shape())
	if err != nil {
		t.Fatal(err)
	}
	rec := &capRecorder{}
	ctx := newRoutingCtx(target).WithRecorder(rec)
	calls := 0
	target.into = func(kernelCtx *Context, inputs, outputs []*tensor.Tensor, _ Attrs) error {
		if kernelCtx.Backend != target || kernelCtx.Recorder != nil || inputs[0] != x || outputs[0] != out {
			t.Fatal("unexpected context, operands, or destination")
		}
		calls++
		for i := range x.Numel() {
			outputs[0].SetF64(x.AtF64(i)*2, i)
		}
		return nil
	}
	if err := ExecuteInto(ctx, OpAdd, []*tensor.Tensor{x}, []*tensor.Tensor{out}, nil); err != nil {
		t.Fatal(err)
	}
	if calls != 1 || len(target.ran) != 0 || len(rec.outputs) != 1 || rec.outputs[0][0] != out {
		t.Fatal("expected one native call recorded against the supplied output")
	}
	if got := out.Storage().F64(); !slices.Equal(got, []float64{4, 6}) {
		t.Fatalf("output = %v", got)
	}
}

func TestRoutedOutputDispatch(t *testing.T) {
	home := &observingBackend{spyBackend: &spyBackend{name: "output-home", kern: scaleKernel}}
	target := &outputRouteProbe{spyBackend: &spyBackend{name: "output-target", kern: scaleKernel}}
	registerRouteBackends(t, home, target)
	x := tensor.FromFloat64(tensor.Shape{2}, []float64{2, 3})
	inputs := []*tensor.Tensor{x}
	dest := tensor.New(tensor.F64, x.Shape())
	outputs := []*tensor.Tensor{dest}
	rec := &capRecorder{}
	ctx := newRoutingCtx(home).WithRecorder(rec).WithOpBackend(OpAdd, target.Name())
	observed, calls := 0, 0
	home.before = func(dst Backend, op Op, in []*tensor.Tensor, _ Attrs) {
		if dst != target || op != OpAdd || in[0] != x {
			t.Fatal("incorrect route notification")
		}
		observed++
	}
	target.into = func(kctx *Context, in, out []*tensor.Tensor, _ Attrs) error {
		calls++
		if kctx.Backend != target || kctx.Recorder != nil || kctx.opBackends[OpAdd] != target.Name() || out[0] != dest || observed != calls {
			t.Fatal("native output kernel received incorrect context, destination or observer order")
		}
		for i, v := range in[0].Storage().F64() {
			out[0].Storage().F64()[i] = 2 * v
		}
		return nil
	}
	if err := ExecuteInto(ctx, OpAdd, inputs, outputs, nil); err != nil {
		t.Fatal(err)
	}
	if calls != 1 || len(target.ran) != 0 || dest.AtF64(1) != 6 || len(rec.outputs) != 1 || rec.outputs[0][0] != dest {
		t.Fatalf("native calls=%d, allocating ops=%v, recorded outputs=%v", calls, target.ran, rec.outputs)
	}
	// Overlap used to work by producing the result before copying it back.
	if err := ExecuteInto(ctx, OpAdd, inputs, inputs, nil); err != nil {
		t.Fatal(err)
	}
	if observed != 2 || calls != 1 || len(target.ran) != 1 || x.AtF64(1) != 6 || len(rec.outputs) != 2 || rec.outputs[1][0] != x {
		t.Fatal("overlapping operation did not retain its compatibility behavior")
	}
	failure := errors.New("output kernel failed")
	target.into = func(*Context, []*tensor.Tensor, []*tensor.Tensor, Attrs) error { return failure }
	if err := ExecuteInto(ctx, OpAdd, inputs, outputs, nil); !errors.Is(err, failure) || observed != 3 || len(rec.outputs) != 2 {
		t.Fatalf("failed kernel returned %v, observer count %d, recorder count %d", err, observed, len(rec.outputs))
	}
}

func TestRoutedOutputPrimaryAndMissingKernel(t *testing.T) {
	primary := &outputRouteProbe{spyBackend: &spyBackend{name: "output-primary", kern: scaleKernel}}
	missing := &outputRouteProbe{spyBackend: &spyBackend{name: "output-missing"}}
	registerRouteBackends(t, primary, missing)
	missing.into = func(*Context, []*tensor.Tensor, []*tensor.Tensor, Attrs) error {
		t.Fatal("an into-only route was selected")
		return nil
	}
	count := 0
	primary.into = func(kctx *Context, in, out []*tensor.Tensor, _ Attrs) error {
		count++
		if kctx.Backend != primary || kctx.Recorder != nil {
			t.Fatal("wrong native context")
		}
		return nil
	}
	x := tensor.New(tensor.F64, tensor.Shape{2})
	out := tensor.New(tensor.F64, x.Shape())
	for _, ctx := range []*Context{
		newRoutingCtx(primary).WithOpBackend(OpMatMul, missing.Name()),
		newRoutingCtx(primary).WithOpBackend(OpAdd, missing.Name()),
		newRoutingCtx(primary).WithOpBackend(OpAdd, primary.Name()),
	} {
		if err := ExecuteInto(ctx, OpAdd, []*tensor.Tensor{x}, []*tensor.Tensor{out}, nil); err != nil {
			t.Fatal(err)
		}
	}
	if count != 3 || len(primary.ran) != 0 {
		t.Fatal("overrides displaced the primary output kernel")
	}
}
