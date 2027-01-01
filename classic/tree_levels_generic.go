//go:build !arm64 || purego || race

package classic

const cartMaxLevels = 4

func cartPrefix[T int | float64](t forestTree, depth int, rows [][]float64, out []T, classes []int) int {
	return 0
}
