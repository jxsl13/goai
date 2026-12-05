//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import "simd/archsimd"

func shortProjectionSIMD() bool { return true }

func checkpointBits(x archsimd.Float32x4) archsimd.Uint32x4 { return x.ToBits() }

func checkpointFloat(x archsimd.Uint32x4) archsimd.Float32x4 { return x.BitsToFloat32() }
