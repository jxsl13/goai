//go:build blas && cgo

package blas

/*
#include <cblas.h>
*/
import "C"

import "github.com/jxsl13/goai/internal/parallel"

func nativeAttentionWorkers(goLimit int) int {
	if goLimit == 1 {
		return 1
	}
	// The caller owns OpenBLAS's process-wide threading configuration.
	// An internally single-threaded pthread build can serve independent
	// Go workers concurrently. Otherwise use ordinary parallel attention.
	if C.openblas_get_num_threads() != 1 || C.openblas_get_parallel() != C.OPENBLAS_THREAD {
		return 0
	}
	return min(goLimit, parallel.Workers())
}
