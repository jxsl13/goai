//go:build cgo && goexperiment.simd

package cpu

import "github.com/jxsl13/goai/backend/cpu/internal/accel"

func init() {
	if m2CheckpointAMXPhysical {
		mhaBandAccelerate = accel.MHABandSGEMM
		mhaBandAccelerateView = accel.MHABandSGEMMView
	}
}
