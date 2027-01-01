package realfft

import (
	"testing"

	"github.com/jxsl13/goai/tensor"
)

var primeImageCases = []imageCase{
	{"tinyprime", 32, 17, 31, tensor.F32},
	{"primecrop", 3, 113, 193, tensor.F32},
	{"fermat", 1, 257, 257, tensor.F64},
	{"primeheight", 1, 337, 512, tensor.F32},
	{"primewidth", 1, 256, 449, tensor.F64},
	{"paired", 1, 241, 386, tensor.F32},
	{"largeprime", 1, 769, 1201, tensor.F32},
	{"fallback", 1, 107, 167, tensor.F64},
	{"composite", 1, 143, 221, tensor.F64},
}

func BenchmarkPrimeFFT(b *testing.B) { benchmarkImages(b, primeImageCases) }
