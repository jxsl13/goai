package strided

import "unsafe"

// OverlapF32 reports whether the two slices contain any common element.
// Check backing ranges because independent WrapFloat32 calls can overlap
// even when the resulting storage objects differ.
func OverlapF32(a, b []float32) bool {
	return Overlap(a, b)
}

// Overlap reports whether two slices share at least one element.
func Overlap[T float32 | float64](a, b []T) bool {
	return len(a) != 0 && len(b) != 0 &&
		uintptr(unsafe.Pointer(&a[0])) <= uintptr(unsafe.Pointer(&b[len(b)-1])) &&
		uintptr(unsafe.Pointer(&b[0])) <= uintptr(unsafe.Pointer(&a[len(a)-1]))
}
