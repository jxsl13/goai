//go:build !arm64 || purego || race

package classic

func svcGradientPrefix(_, _, _ []float64, _, _ float64) int { return 0 }

func svcWorkingSetMin(sets []svcSMOBlock, e []float64) (int, float64) {
	return svcWorkingSetMinScalar(sets, e)
}

func svcWorkingPartner(sets []svcSMOBlock, e, diag, ki []float64, kii, up float64) (int, float64, float64) {
	return svcWorkingPartnerScalar(sets, e, diag, ki, kii, up)
}
