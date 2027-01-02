//go:build !arm64 || purego || race

package classic

func (p *indexedLloyd) accumulateCSR(labels, counts []int, sums []float64) bool { return false }
