//go:build !arm64 || purego

package vision

func rgbaPlanes(_ []byte, _, _, _ []float32) int  { return 0 }
func nrgbaPlanes(_ []byte, _, _, _ []float32) int { return 0 }
func grayPlanes(_ []byte, _, _, _ []float32) int  { return 0 }

func normalize32(dst, src []float32, m, d float32) { normalizeScalar(dst, src, m, d) }
func normalize64(dst, src []float64, m, d float64) { normalizeScalar(dst, src, m, d) }

var (
	transpose32 func(*float32, *float32, int, int, float32, float32)
	transpose64 func(*float64, *float64, int, int, float64, float64)
)

func chromaPrefix(_, _, _ []byte, _, _ int, _ []byte, _, _, _ []float32) int { return 0 }
