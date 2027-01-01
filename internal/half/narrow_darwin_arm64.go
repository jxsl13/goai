package half

import "syscall"

// A missing capability flag leaves the integer NEON path active.
var hasBF16 = func() bool {
	enabled, err := syscall.SysctlUint32("hw.optional.arm.FEAT_BF16")
	return err == nil && enabled == 1
}()

//go:noescape
func narrowBF16Native(dst *uint16, src *float32, count int) (ok bool)

//go:noescape
func narrowF16Blocks(dst *uint16, src *float32, count int) (done int)

func narrowF16Prefix(dst []uint16, src []float32) int {
	if n := len(src) &^ 15; n != 0 {
		return narrowF16Blocks(&dst[0], &src[0], n)
	}
	return 0
}

func tryNativeBF16(dst *uint16, src *float32, n int) bool {
	return hasBF16 && narrowBF16Native(dst, src, n)
}

// NativeBF16 reports hardware support for BFCVTN. Callers must also
// verify the floating-point control settings before using it.
func NativeBF16() bool { return hasBF16 }
