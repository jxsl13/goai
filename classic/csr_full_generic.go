//go:build !arm64 || purego || race

package classic

func (x CSR) validFullRows() bool { return false }
