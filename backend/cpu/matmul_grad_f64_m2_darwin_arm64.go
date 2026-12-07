package cpu

import (
	"runtime"
	"syscall"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

var f64AMXPerformanceCores = func() uint32 {
	cores, _ := syscall.SysctlUint32("hw.perflevel0.logicalcpu")
	return cores
}()

func (cpu *Backend) canParallelMatMulGradF64(ctx *backend.Context, a, b, cotangent *tensor.Tensor) bool {
	if gemmF64AMX == nil || f64AMXPerformanceCores < 8 || runtime.GOMAXPROCS(0) < 8 ||
		cpu != std || ctx == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() ||
		a == nil || b == nil || cotangent == nil ||
		a.Dtype() != tensor.F64 || b.Dtype() != tensor.F64 || cotangent.Dtype() != tensor.F64 ||
		a.Ndim() != 2 || b.Ndim() != 2 || cotangent.Ndim() != 2 {
		return false
	}
	if ctx.Backend != cpu {
		scope, ok := ctx.Backend.(*gptAttentionF64Backend)
		if !ok || scope == nil || scope.Backend != cpu {
			return false
		}
	}
	m, k, n := a.Shape()[0], a.Shape()[1], b.Shape()[1]
	if min(m, k, n) < 128 || max(m, k, n) > 4096 ||
		m%16 != 0 || k%32 != 0 || n%32 != 0 ||
		b.Shape()[0] != k || cotangent.Shape()[0] != m || cotangent.Shape()[1] != n {
		return false
	}
	work := int64(m) * int64(k) * int64(n)
	if work < 1<<25 || work > 1<<29 {
		return false
	}
	// Both transposed views must remain eligible for the native products.
	_, _, okA := hostmatmul.BLASLayout(a)
	_, _, okB := hostmatmul.BLASLayout(b)
	_, _, okG := hostmatmul.BLASLayout(cotangent)
	return okA && okB && okG
}
