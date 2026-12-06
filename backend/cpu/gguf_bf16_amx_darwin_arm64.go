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
	if !residentBF16AMXPhysical || gemmF32AMX == nil || m < 32 ||
		n < 128 || n%32 != 0 || k < 128 || k > 8192 || k%4 != 0 {
		return false
	}
	packWeights := func(panel []float32, col int) {
		widenCheckpointBF16PanelAMX(&panel[0], &w.packed[col*k], k)
		widenCheckpointBF16PanelAMX(&panel[16], &w.packed[(col+16)*k], k)
	}

	// Bound activation scratch and absorb a short tail into the last
	// block instead of packing the weights again for one tile.
	const blockRows, tileRows = 256, 32
	for first := 0; first < m; {
		rows := min(blockRows, m-first)
		if m-first-rows <= tileRows {
			rows = m - first
		}
		matmulAMXPackedWeights(input[first*k:], dst[first*n:], rows, k, n, k, packWeights)
		first += rows
	}
	return true
}
