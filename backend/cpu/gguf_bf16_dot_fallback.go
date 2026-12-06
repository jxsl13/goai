//go:build (goexperiment.simd && (arm64 || (amd64 && !bf16dot))) || (arm64 && bf16resident)

package cpu

func prepareResidentBF16Dot([]uint16, int, int) []uint16 { return nil }

func residentBF16DotInput([]float32) []uint32 { return nil }

func residentBF16DotProduct([]uint32, []uint16, []float32, int, int, int) {}

func residentBF16DotBatch([]uint32, []uint16, []float32, int, int, int) {}
