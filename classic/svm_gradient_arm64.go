//go:build !purego && !race

package classic

//go:noescape
func svcGradient8(dst, a, b *float64, n int, x, y float64)

func svcGradientPrefix(dst, a, b []float64, x, y float64) int {
	n := len(dst) &^ 7
	if n < 16 {
		return 0
	}
	var other *float64
	if b != nil {
		other = &b[0]
	}
	svcGradient8(&dst[0], &a[0], other, n, x, y)
	return n
}

//go:noescape
func svcMinUp(sets *svcSMOBlock, e *float64, count int) (index int, minimum float64)

//go:noescape
func svcPartner(sets *svcSMOBlock, e, diag, ki *float64, count int, kii, up, tau float64) (index int, curvature, maximum float64)

func svcWorkingSetMin(sets []svcSMOBlock, e []float64) (int, float64) {
	if len(sets) == 0 || len(e) == 0 {
		return svcWorkingSetMinScalar(sets, e)
	}
	return svcMinUp(&sets[0], &e[0], len(sets))
}

func svcWorkingPartner(sets []svcSMOBlock, e, diag, ki []float64, kii, up float64) (int, float64, float64) {
	if len(sets) == 0 || len(e) == 0 {
		return svcWorkingPartnerScalar(sets, e, diag, ki, kii, up)
	}
	return svcPartner(&sets[0], &e[0], &diag[0], &ki[0], len(sets), kii, up, 1e-12)
}
