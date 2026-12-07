package cpu

import (
	"runtime"
	"syscall"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

var amxPerformanceCores = func() uint32 {
	cores, _ := syscall.SysctlUint32("hw.perflevel0.logicalcpu")
	return cores
}()

func (cpu *Backend) canParallelMatMulGradM2(ctx *backend.Context, a, b, cotangent *tensor.Tensor, dtype tensor.Dtype) bool {
	if !bf16amx.Available() || amxPerformanceCores < 8 || runtime.GOMAXPROCS(0) < 8 ||
		cpu != std || ctx == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() ||
		a == nil || b == nil || cotangent == nil ||
		a.Dtype() != dtype || b.Dtype() != dtype || cotangent.Dtype() != dtype ||
		a.Ndim() != 2 || b.Ndim() != 2 || cotangent.Ndim() != 2 {
		return false
	}
	if ctx.Backend != cpu {
		scope, ok := ctx.Backend.(*gptAttentionF64Backend)
		if dtype != tensor.F64 || !ok || scope == nil || scope.Backend != cpu {
			return false
		}
	}
	m, k, n := a.Shape()[0], a.Shape()[1], b.Shape()[1]
	if min(m, k, n) < 1 || max(m, k, n) > 8192 ||
		b.Shape()[0] != k || cotangent.Shape()[0] != m || cotangent.Shape()[1] != n {
		return false
	}
	work := int64(m) * int64(k) * int64(n)
	if n == 2 || n == 4 {
		// The two narrow gradients use the short-contraction and
		// transposed-left NEON paths. Small workloads lose to fork/join.
		return m >= 512 && m <= 8192 && k >= 128 && k <= 4096 && k%4 == 0 &&
			work >= 1<<19 && work <= 1<<24 &&
			a.IsContiguous() && b.IsContiguous() && cotangent.IsContiguous()
	}
	if min(m, k, n) < 128 || max(m, k, n) > 4096 ||
		m%32 != 0 || k%32 != 0 || n%32 != 0 || work < 1<<25 || work > 1<<29 {
		return false
	}
	// Both transposed views must remain eligible for the native products.
	_, _, okA := hostmatmul.BLASLayout(a)
	_, _, okB := hostmatmul.BLASLayout(b)
	_, _, okG := hostmatmul.BLASLayout(cotangent)
	return okA && okB && okG
}
