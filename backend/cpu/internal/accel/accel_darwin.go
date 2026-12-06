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

#if __has_include(<vecLib/thread_api.h>)
#include <vecLib/thread_api.h>
#define ACCEL_HAS_THREAD_MODE 1
#endif

static int has_thread_mode(void) {
#ifdef ACCEL_HAS_THREAD_MODE
    if (__builtin_available(macOS 15.0, *)) return 1;
#endif
    return 0;
}

static int sgemv_checkpoint(const float *a, const float *b, float *out, int m, int k, int n,
                            int lda, int ldb, int ldc, int single_thread) {
#ifdef ACCEL_HAS_THREAD_MODE
    enum BLAS_THREADING old;
    if (__builtin_available(macOS 15.0, *)) {
        if (single_thread) {
            old = BLASGetThreading();
            BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        }
    }
#endif
    for (int i = 0; i < m; ++i) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, n, k, 1, b, ldb,
                    a + (size_t)i*lda, 1, 0, out + (size_t)i*ldc, 1);
    }
#ifdef ACCEL_HAS_THREAD_MODE
    if (__builtin_available(macOS 15.0, *)) {
        if (single_thread) BLASSetThreading(old);
    }
#endif
    uint32_t invalid = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint32_t bits;
            memcpy(&bits, out + (size_t)i*ldc + j, sizeof(bits));
            invalid |= (bits & 0x7f800000u) == 0x7f800000u;
        }
    }
    return invalid == 0;
}

static int mha_band_sgemm(const float *a, const float *b, float *out, int m, int k, int lda, int ldb, int ldc, int n, int ta) {
#ifdef ACCEL_HAS_THREAD_MODE
    enum BLAS_THREADING old;
    if (__builtin_available(macOS 15.0, *)) {
        old = BLASGetThreading();
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    }
#endif
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, CblasNoTrans, m, n, k,
                1.0, a, lda, b, ldb, 0.0, out, ldc);
#ifdef ACCEL_HAS_THREAD_MODE
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(old);
    }
#endif

    uint32_t exceptional = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint32_t bits;
            memcpy(&bits, out + (size_t)i*ldc + j, sizeof(bits));
            uint32_t magnitude = bits & 0x7fffffffu;
            exceptional |= magnitude < 0x00800000u || magnitude >= 0x7f800000u;
        }
    }
    return exceptional == 0;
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

// DGEMM stores a dense row-major product, optionally transposing A.
func DGEMM(a, b, out []float64, m, k, n int, transposedA bool) {
	lda := k
	transpose := C.enum_CBLAS_TRANSPOSE(C.CblasNoTrans)
	if transposedA {
		lda = m
		transpose = C.CblasTrans
	}
	C.cblas_dgemm(C.CblasRowMajor, transpose, C.CblasNoTrans, C.int(m), C.int(n), C.int(k), 1,
		(*C.double)(&a[0]), C.int(lda), (*C.double)(&b[0]), C.int(n), 0, (*C.double)(&out[0]), C.int(n))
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

// HasThreadMode reports whether Accelerate can limit a BLAS call on its
// current thread without changing other workers' settings.
func HasThreadMode() bool { return C.has_thread_mode() != 0 }

// SGEMVCheckpoint multiplies consecutive rows of checkpoint weights and
// stores only the requested output columns. All slices start at the first
// element of their view. It reports whether every result is finite.
func SGEMVCheckpoint(a, b, out []float32, m, k, n, lda, ldb, ldc int, singleThread bool) bool {
	var one C.int
	if singleThread {
		one = 1
	}
	return C.sgemv_checkpoint((*C.float)(&a[0]), (*C.float)(&b[0]), (*C.float)(&out[0]),
		C.int(m), C.int(k), C.int(n), C.int(lda), C.int(ldb), C.int(ldc), one) != 0
}

// MHABandSGEMM runs one single-threaded Accelerate product while the
// caller schedules independent attention heads and row bands. It reports
// whether all written elements were normal finite float32 values.
func MHABandSGEMM(a, b, out []float32, rows, inner, stride, columns int) bool {
	return MHABandSGEMMView(a, b, out, rows, inner, columns, inner, stride, stride, false)
}

// MHABandSGEMMView passes physical row strides and an optional left
// transpose without materializing either operand. It checks the written
// rectangle for the same exceptional values as MHABandSGEMM.
func MHABandSGEMMView(a, b, out []float32, rows, inner, columns, lda, ldb, ldc int, transposeA bool) bool {
	var ta C.int
	if transposeA {
		ta = 1
	}
	return C.mha_band_sgemm((*C.float)(&a[0]), (*C.float)(&b[0]), (*C.float)(&out[0]),
		C.int(rows), C.int(inner), C.int(lda), C.int(ldb), C.int(ldc), C.int(columns), ta) != 0
}
