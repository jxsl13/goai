//go:build goexperiment.simd && !bf16dot4

package cpu

var checkpointBF16AVX512Single = checkpointBF16Tile1x16AVX512
