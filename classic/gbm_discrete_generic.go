//go:build !arm64 || purego || race

package classic

func (*histBuilder) buildPairs(_ []int, _ int) bool { return false }
