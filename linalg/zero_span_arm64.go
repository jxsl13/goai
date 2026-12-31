//go:build !purego && !race

package linalg

//go:noescape
func zeroBlocks(x []float64) bool
