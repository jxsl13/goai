//go:build !purego && !race

package rl

//go:noescape
func hotBlock(x []float64) int

//go:noescape
func policyBlocks(dst *int, rows *[]float64, count, width int) int

func policyPrefix(dst []int, rows [][]float64, width int) int {
	if len(dst) == 0 || width < 8 || width%8 != 0 || width > 1024 {
		return 0
	}
	// Bound the uninterrupted assembly work on very large tables.
	batch := (1 << 16) / width
	i := 0
	for i < len(dst) {
		count := min(batch, len(dst)-i)
		done := policyBlocks(&dst[i], &rows[i], count, width)
		i += done
		if done < count {
			break
		}
	}
	return i
}

// For a single very wide row, fmath's block maximum needs a shorter
// second scan to find the first winning index.
func nativeGreedy(row []float64) int {
	var best int
	if len(row) >= 32 && len(row)%8 == 0 && len(row) <= 256 && policyBlocks(&best, &row, 1, len(row)) == 1 {
		return best
	}
	return -1
}
