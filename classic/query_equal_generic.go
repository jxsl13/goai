//go:build !arm64 || purego || race

package classic

func sameQuery(a, b []float64) bool { return &a[0] == &b[0] || sameQueryTail(a, b) }
