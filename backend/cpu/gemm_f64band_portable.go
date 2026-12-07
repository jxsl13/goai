//go:build !arm64 && !(amd64 && goexperiment.simd)

package cpu

func gemmF64Band(A, B, C []float64, loRow, hiRow, k, n int) {
	gemmF64BandPortable(A, B, C, loRow, hiRow, k, n)
}

// Short transposed products use independent scalar dot products.
const directTransposedRows, maxTransposedRows = 16, 16
