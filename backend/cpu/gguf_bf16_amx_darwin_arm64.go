//go:build goexperiment.simd && !bf16resident

package cpu

import "syscall"

var residentBF16AMXPhysical = func() bool {
	guest, err := syscall.SysctlUint32("kern.hv_vmm_present")
	return err == nil && guest == 0
}()

//go:noescape
func widenCheckpointBF16PanelAMX(dst *float32, weights *uint16, features int)

func (w *residentBF16Weight) matmulWide(input, dst []float32, m int) bool {
	k, n := w.k, w.n
	if !residentBF16AMXPhysical || gemmF32AMX == nil || m < 32 || m > 256 ||
		n < 128 || n%32 != 0 || k < 128 || k > 8192 || k%4 != 0 {
		return false
	}
	matmulAMXPackedWeights(input, dst, m, k, n, k, func(panel []float32, col int) {
		widenCheckpointBF16PanelAMX(&panel[0], &w.packed[col*k], k)
		widenCheckpointBF16PanelAMX(&panel[16], &w.packed[(col+16)*k], k)
	})
	return true
}
