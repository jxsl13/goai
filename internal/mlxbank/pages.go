// Package mlxbank defines the storage shared by the MLX reader, Metal
// expert decoder and its memory planner.
package mlxbank

import (
	"math"
	"os"
	"runtime"
	"unsafe"
)

// Allocate aligns whole-page expert stacks on macOS so Metal can borrow
// exactly their bytes without exposing other tensors or heap objects.
func Allocate(size int) []byte {
	page := os.Getpagesize()
	if runtime.GOOS != "darwin" || size < page || size%page != 0 || size > math.MaxInt-(page-1) {
		return make([]byte, size)
	}
	storage := make([]byte, size+page-1)
	start := int(-uintptr(unsafe.Pointer(&storage[0])) % uintptr(page))
	return storage[start : start+size : start+size]
}

// Shareable requires whole, page-aligned backing storage.
func Shareable(data []byte) bool {
	page := os.Getpagesize()
	return runtime.GOOS == "darwin" && len(data) > 0 && len(data)%page == 0 && uintptr(unsafe.Pointer(&data[0]))%uintptr(page) == 0
}
