//go:build darwin && cgo && arm64 && goexperiment.simd

package accel

// The actual Accelerate binding. ACCELERATE_NEW_LAPACK opts into the modern
// (ILP64-clean) headers per Apple's guidance; row-major + NoTrans means no
// transpose copies. cgo is opt-in per §C2, precedented by backend/metal's
// `darwin && cgo` gating.

/*
#cgo CFLAGS: -DACCELERATE_NEW_LAPACK=1
#cgo LDFLAGS: -framework Accelerate
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <string.h>

static int sgemm_views(const float *a, const float *b, float *c, int m, int k, int n,
                       int lda, int ldb, int ta, int tb) {
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
                tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, lda, b, ldb, 0, c, n);
    uint32_t invalid = 0;
    for (size_t i = 0; i < (size_t)m*n; ++i) {
        uint32_t bits;
        memcpy(&bits, c+i, sizeof(bits));
        invalid |= (bits & 0x7f800000u) == 0x7f800000u;
    }
    return invalid == 0;
}

*/
import "C"

func init() { SGEMM, SGEMV = sgemm, sgemv }

func sgemm(a, b, c []float32, m, k, n int) {
	C.cblas_sgemm(C.CblasRowMajor, C.CblasNoTrans, C.CblasNoTrans,
		C.int(m), C.int(n), C.int(k), 1.0,
		(*C.float)(&a[0]), C.int(k),
		(*C.float)(&b[0]), C.int(n), 0.0,
		(*C.float)(&c[0]), C.int(n))
}

// sgemv: y[n] = x[k]·w[k,n]. w is row-major [k,n] (lda=n), so the op is
// y = wᵀ·x → CblasTrans with M=k rows, N=n cols; BLAS then takes x of length
// M=k and writes y of length N=n. Orientation is pinned by the parity test in
// backend/cpu (gemm_gemv_test.go) against a scalar dot-product reference.
func sgemv(w, x, y []float32, k, n int) {
	C.cblas_sgemv(C.CblasRowMajor, C.CblasTrans,
		C.int(k), C.int(n), 1.0,
		(*C.float)(&w[0]), C.int(n),
		(*C.float)(&x[0]), 1, 0.0,
		(*C.float)(&y[0]), 1)
}

// SGEMMViews multiplies two row-major views using their physical row strides.
// It reports whether all output values are finite. The slices start at
// the first logical element of each operand.
func SGEMMViews(a, b, c []float32, m, k, n, lda, ldb int, transA, transB bool) bool {
	var ta, tb C.int
	if transA {
		ta = 1
	}
	if transB {
		tb = 1
	}
	return C.sgemm_views((*C.float)(&a[0]), (*C.float)(&b[0]), (*C.float)(&c[0]), C.int(m), C.int(k), C.int(n), C.int(lda), C.int(ldb), ta, tb) != 0
}
