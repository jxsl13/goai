//go:build !purego && !race

package classic

const gbmNativePrefix = true

//go:noescape
func gbmScore4(dst *float64, rows *[]float64, trees *gbmShallow, count int, base, rate float64)

func gbmScorePrefix(dst []float64, rows [][]float64, trees []gbmShallow, base, rate float64) int {
	if len(trees) < 4 {
		return 0
	}
	i := 0
	for ; i+4 <= len(rows); i += 4 {
		gbmScore4(&dst[i], &rows[i], &trees[0], len(trees), base, rate)
	}
	return i
}
