//go:build darwin && cgo

// Command kernelsearch compares forms of Metal kernels on the machine it runs
// on. It is a developer tool: inference does not depend on it, and winners are
// written into the kernels by hand. docs/perf-notes-kernel-search.md records
// the results on an M2 Pro.
//
//	go run ./internal/kernelsearch q8       # one input row, Q8_0 weights
//	go run ./internal/kernelsearch matmul   # Metal 4 matmul2d against SIMD-group matrices
//	go run ./internal/kernelsearch offsets  # start addresses of parallel experts
//
// Every form of a product is compared with a float64 reference before its
// time counts. The search also contains a form that skips the last block, and
// fails if the comparison accepts it.
package main

// #cgo CFLAGS: -x objective-c -fobjc-arc -O2
// #cgo LDFLAGS: -framework Foundation -framework Metal
// #include <stdlib.h>
// int search_q8(const char *source);
// int search_matmul(const char *source);
// int search_offsets(const char *source);
import "C"

import (
	_ "embed"
	"fmt"
	"os"
	"unsafe"
)

//go:embed q8.metal
var q8Source string

//go:embed matmul.metal
var matmulSource string

//go:embed offsets.metal
var offsetsSource string

func main() {
	probe := ""
	if len(os.Args) == 2 {
		probe = os.Args[1]
	}
	run := func(source string, search func(*C.char) C.int) {
		text := C.CString(source)
		defer C.free(unsafe.Pointer(text))
		if search(text) != 0 {
			os.Exit(1)
		}
	}
	switch probe {
	case "q8":
		run(q8Source, func(s *C.char) C.int { return C.search_q8(s) })
	case "matmul":
		run(matmulSource, func(s *C.char) C.int { return C.search_matmul(s) })
	case "offsets":
		run(offsetsSource, func(s *C.char) C.int { return C.search_offsets(s) })
	default:
		fmt.Fprintln(os.Stderr, "usage: kernelsearch q8|matmul|offsets")
		os.Exit(2)
	}
}
