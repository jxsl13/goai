//go:build blas && cgo && (darwin || linux)

package blas

/*
#cgo darwin CFLAGS: -DACCELERATE_NEW_LAPACK=1
#cgo darwin LDFLAGS: -framework Accelerate
#cgo linux pkg-config: openblas
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

static void host_blas_product(int f64, int m, int k, int n,
                              int ta, int lda, const void *a, int tb, int ldb, const void *b, void *c) {
    if (m == 1 || n == 1) {
        // For a left row vector, compute B-transpose times x.
        int left = m == 1;
        int transposed = left ? !tb : ta;
        int len_x = k, len_y = left ? n : m;
        int rows = transposed ? len_x : len_y, cols = transposed ? len_y : len_x;
        int ld = left ? ldb : lda;
        int inc = left ? (ta ? lda : 1) : (tb ? 1 : ldb);
        const void *mat = left ? b : a, *x = left ? a : b;
        if (f64) {
            cblas_dgemv(CblasRowMajor, transposed ? CblasTrans : CblasNoTrans,
                        rows, cols, 1, mat, ld, x, inc, 0, c, 1);
        } else {
            cblas_sgemv(CblasRowMajor, transposed ? CblasTrans : CblasNoTrans,
                        rows, cols, 1, mat, ld, x, inc, 0, c, 1);
        }
    } else if (f64) {
        cblas_dgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    m, n, k, 1, a, lda, b, ldb, 0, c, n);
    } else {
        cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    m, n, k, 1, a, lda, b, ldb, 0, c, n);
    }
}
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/tensor"
)

// Apple Silicon installs its multi-query kernel when the native SIMD build
// and thread-local Accelerate controls are available.
var attentionKernel backend.Kernel = attention

type provider struct{ hostExpertKernels }

func (provider) Name() backend.Name    { return backend.BLAS }
func (provider) Device() tensor.Device { return tensor.CPU() }
func (provider) Synchronize() error    { return nil }

func (provider) Kernel(op backend.Op, dtype tensor.Dtype) (backend.Kernel, bool) {
	if op == backend.OpTiedProjection && (dtype == tensor.F32 || dtype == tensor.F64) {
		return hostmatmul.TiedProjection, true
	}
	if op == backend.OpMatMul && (dtype == tensor.F32 || dtype == tensor.F64) {
		return product, true
	}
	if op == backend.OpMHA && dtype == tensor.F32 {
		return attentionKernel, true
	}
	return nil, false
}

func (provider) IntoKernel(op backend.Op, dtype tensor.Dtype) (backend.IntoKernel, bool) {
	if op == backend.OpMatMul && (dtype == tensor.F32 || dtype == tensor.F64) {
		return productInto, true
	}
	return nil, false
}

type hostExpertKernels = hostmoe.Provider[provider]

func init() { backend.Register(provider{}) }

func dimensions(in []*tensor.Tensor) (m, k, n int, err error) {
	m, k, n, err = hostmatmul.Dimensions(backend.BLAS.String(), in)
	if err == nil && (max(m, k, n) > math.MaxInt32 || (n > 0 && m > math.MaxInt/n)) {
		err = fmt.Errorf("blas: dimensions %d x %d x %d exceed the native integer range", m, k, n)
	}
	return m, k, n, err
}

func product(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	m, k, n, err := dimensions(in)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(ctx.Device(), in[0].Dtype(), tensor.Shape{m, n})
	multiply(in[0], in[1], out, m, k, n)
	return []*tensor.Tensor{out}, nil
}

func productInto(_ *backend.Context, in, outputs []*tensor.Tensor, _ backend.Attrs) error {
	m, k, n, err := dimensions(in)
	if err != nil {
		return err
	}
	out, err := hostmatmul.Destination("blas", in, outputs, m, n)
	if err != nil {
		return err
	}
	multiply(in[0], in[1], out, m, k, n)
	return nil
}

// A matrix describes the physical row-major buffer passed to CBLAS.
type matrix struct {
	data      unsafe.Pointer
	ld, trans C.int
}

type multiplication struct {
	a, b    matrix
	out     unsafe.Pointer
	m, k, n int
	f64     C.int
}

func (p multiplication) run() {
	C.host_blas_product(p.f64, C.int(p.m), C.int(p.k), C.int(p.n),
		p.a.trans, p.a.ld, p.a.data, p.b.trans, p.b.ld, p.b.data, p.out)
}

// shortProduct is installed on hosts with a measured short-batch specialization.
var shortProduct func(multiplication) bool

func address(t *tensor.Tensor) unsafe.Pointer {
	if t.Dtype() == tensor.F64 {
		return unsafe.Pointer(&t.Storage().F64()[t.Offset()])
	}
	return unsafe.Pointer(&t.Storage().F32()[t.Offset()])
}

// layout expresses dense, padded and transposed views directly in CBLAS.
// Other strided views are gathered in logical row order before the call.
func layout(t *tensor.Tensor) matrix {
	if ld, tr, ok := hostmatmul.BLASLayout(t); ok {
		var flag C.int
		if tr {
			flag = 1
		}
		return matrix{data: address(t), ld: C.int(ld), trans: flag}
	}
	return matrix{data: address(t.Contiguous()), ld: C.int(t.Shape()[1])}
}

func multiply(a, b, out *tensor.Tensor, m, k, n int) {
	if m == 0 || n == 0 {
		return
	}
	if k == 0 {
		if out.Dtype() == tensor.F64 {
			clear(out.Storage().F64()[:m*n])
		} else {
			clear(out.Storage().F32()[:m*n])
		}
		return
	}
	p := multiplication{a: layout(a), b: layout(b), out: address(out), m: m, k: k, n: n}
	if out.Dtype() == tensor.F64 {
		p.f64 = 1
	}
	if shortProduct == nil || !shortProduct(p) {
		p.run()
	}
}
