package cpu

import (
	"math"
	"runtime"
)

func init() {
	gemmConvF32Band = gemmConvF32BandNeon
}

func gemmF64Band(A, B, C []float64, loRow, hiRow, k, n int) {
	gemmF64BandPortable(A, B, C, loRow, hiRow, k, n)
}

func gemmConvF32BandNeon(A, B, C []float64, loRow, hiRow, k, n int) {
	if k < 16 || n < 16 || hiRow-loRow < 4 {
		gemmF64BandPortable(A, B, C, loRow, hiRow, k, n)
		return
	}
	end := hiRow - (hiRow-loRow)%4
	cols := n - n%8
	for col := 0; col < cols; col += 8 {
		for row := loRow; row < end; row += 4 {
			gemmF64Tile4x8Neon(&A[row*k], &B[col], &C[row*n+col], k, k, n, n)
		}
	}
	for row := loRow; row < end; row += 4 {
		gemmF64FourRowTail(A, B, C, row, k, n, cols)
	}
	// Keep the portable kernel's NaN payload selection for exceptional inputs.
	for _, v := range C[loRow*n : end*n] {
		if math.Float64bits(v)&0x7ff0000000000000 == 0x7ff0000000000000 {
			clear(C[loRow*n : end*n])
			gemmF64BandPortable(A, B, C, loRow, hiRow, k, n)
			return
		}
	}
	if end < hiRow {
		gemmF64BandPortable(A, B, C, end, hiRow, k, n)
	}
}

// gemmF64Full shares packed B panels across row tiles when they can be reused.
func gemmF64Full(A, B, C []float64, m, k, n int) bool {
	if m < 4 || k == 0 || n < 8 {
		return false
	}
	if m < 8 && k >= 8 && k <= 64 && n >= 256 && runtime.GOMAXPROCS(0) > 1 {
		// With one four-row tile there is no second tile to reuse a packed
		// B panel. Read it directly and share the output columns.
		panels := n / 8
		parallelWork(panels, 8*k*m, func(lo, hi int) {
			for panel := lo; panel < hi; panel++ {
				col := 8 * panel
				gemmF64Tile4x8Neon(&A[0], &B[col], &C[col], k, k, n, n)
			}
			end := hi * 8
			if hi == panels {
				gemmF64FourRowTail(A, B, C, 0, k, n, end)
				end = n
			}
			for row := 4; row < m; row++ {
				gemvF64Cols(A[row*k:(row+1)*k], B, C[row*n:(row+1)*n], k, n, lo*8, end)
			}
		})
		return true
	}
	// The default build can consume a full panel as soon as its worker
	// packs it, keeping one right panel per worker on full-tile shapes.
	if !f32NativeKernels && m >= 16 && k >= 64 && n >= 64 && m%4 == 0 && n%8 == 0 {
		gemmF64Panels(A, B, C, m, k, n)
		return true
	}
	panels := n / 8
	packP := getF64GemmPack(panels * k * 8)
	defer putF64GemmPack(packP)
	packed := *packP
	parallelWork(panels, k*8, func(lo, hi int) {
		packBPanelsF64(B, packed, lo, hi, k, n)
	})

	fullRows := m - m%4
	rowTiles := fullRows / 4
	parallelWork(rowTiles, 4*k*n, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			i := tile * 4
			for panel := 0; panel < panels; panel++ {
				j := panel * 8
				gemmF64Tile4x8Neon(&A[i*k], &packed[panel*k*8], &C[i*n+j], k, k, 8, n)
			}
			gemmF64FourRowTail(A, B, C, i, k, n, panels*8)
		}
	})
	if fullRows < m {
		gemmF64BandPortable(A, B, C, fullRows, m, k, n)
	}
	return true
}

func packBPanelsF64(B, packed []float64, loPanel, hiPanel, k, n int) {
	for panel := loPanel; panel < hiPanel; panel++ {
		packBPanelF64(B, packed[panel*k*8:(panel+1)*k*8], panel*8, k, n)
	}
}

func packBPanelF64(B, dst []float64, col, k, n int) {
	for p := 0; p < k; p++ {
		copy(dst[p*8:p*8+8], B[p*n+col:p*n+col+8])
	}
}

func gemmF64FourRowTail(A, B, C []float64, i, k, n, jLo int) {
	if jLo == n {
		return
	}
	a0 := A[(i+0)*k : (i+1)*k]
	a1 := A[(i+1)*k : (i+2)*k]
	a2 := A[(i+2)*k : (i+3)*k]
	a3 := A[(i+3)*k : (i+4)*k]
	c0 := C[(i+0)*n : (i+1)*n]
	c1 := C[(i+1)*n : (i+2)*n]
	c2 := C[(i+2)*n : (i+3)*n]
	c3 := C[(i+3)*n : (i+4)*n]
	for j := jLo; j < n; j++ {
		v0, v1, v2, v3 := c0[j], c1[j], c2[j], c3[j]
		bo := j
		for p := 0; p < k; p++ {
			bv := B[bo]
			v0 += a0[p] * bv
			v1 += a1[p] * bv
			v2 += a2[p] * bv
			v3 += a3[p] * bv
			bo += n
		}
		c0[j], c1[j], c2[j], c3[j] = v0, v1, v2, v3
	}
}

// A batch with two four-row tiles can reuse the same packed right panel.
const directTransposedRows, maxTransposedRows = 7, 128

func gemmF64TransposedPanel(a, b, c []float64, m, k, n int) {
	i := 0
	if n == 8 {
		for ; i+4 <= m; i += 4 {
			gemmF64Tile4x8Neon(&a[i*k], &b[0], &c[i*n], k, k, n, n)
		}
	}
	if i < m {
		gemmF64BandPortable(a, b, c, i, m, k, n)
	}
}

func gemmF64Panels(a, b, c []float64, m, k, n int) {
	const width = 8
	parallelWork(n/width, width*m*k, func(lo, hi int) {
		pack := getF64GemmPack(k * width)
		defer putF64GemmPack(pack)
		for p := lo; p < hi; p++ {
			col := p * width
			packBPanelF64(b, *pack, col, k, n)
			for row := 0; row < m; row += 4 {
				gemmF64Tile4x8Neon(&a[row*k], &(*pack)[0], &c[row*n+col], k, k, width, n)
			}
		}
	})
}
