//go:build !purego && !race

package rl

//go:noescape
func hotBlock(x []float64) int

//go:noescape
func policyBlocks(dst *int, rows *[]float64, count, width int) int

func blockedActions(width int) bool {
	return width >= 128 && width <= 1<<16 && width%64 == 0
}

func policyPrefix(dst []int, rows [][]float64, width int) int {
	if len(dst) == 0 || width < 8 || width%8 != 0 || width > 1024 && !blockedActions(width) {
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

// Keep the same bounded kernel for individual action selections.
func nativeGreedy(row []float64) int {
	var best int
	n := len(row)
	if (n >= 32 && n <= 256 && n%8 == 0 || blockedActions(n)) && policyBlocks(&best, &row, 1, n) == 1 {
		return best
	}
	return -1
}
