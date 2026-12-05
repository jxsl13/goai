//go:build darwin && arm64 && goexperiment.simd && !cgo

package cpu

import (
	"runtime"
	"syscall"
)

var parallelCheckpointM2Pro = func() bool {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	return err == nil && brand == "Apple M2 Pro"
}()

// ParallelMatMul reports whether the pure SIMD path can schedule short
// checkpoint projections concurrently on the tuned M2 Pro.
func (*Backend) ParallelMatMul(rows int) bool {
	workers := runtime.GOMAXPROCS(0)
	return parallelCheckpointM2Pro && workers >= 4 && (rows >= 4 || workers <= 8)
}
