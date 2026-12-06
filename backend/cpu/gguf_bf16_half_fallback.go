//go:build (amd64 && goexperiment.simd && !bf16half) || (arm64 && (goexperiment.simd || bf16resident))

package cpu

func prepareCheckpointHalf([]uint16) ([]uint16, float32)              { return nil, 0 }
func checkpointHalfActivations([]float32, []float32, float32) bool    { return false }
func (*residentBF16Weight) halfSingle([]float32, []float32, int, int) {}
