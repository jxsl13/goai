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
                              int ta, int lda, void *a, int tb, int ldb, void *b, void *c) {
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
	"github.com/jxsl13/goai/tensor"
)

type provider struct{}

func (provider) Name() backend.Name    { return backend.BLAS }
func (provider) Device() tensor.Device { return tensor.CPU() }
func (provider) Synchronize() error    { return nil }

func (provider) Kernel(op backend.Op, dtype tensor.Dtype) (backend.Kernel, bool) {
	if op == backend.OpMatMul && (dtype == tensor.F32 || dtype == tensor.F64) {
		return product, true
	}
	return nil, false
}

func (provider) IntoKernel(op backend.Op, dtype tensor.Dtype) (backend.IntoKernel, bool) {
	if op == backend.OpMatMul && (dtype == tensor.F32 || dtype == tensor.F64) {
		return productInto, true
	}
	return nil, false
}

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

// layout expresses dense, padded and transposed views directly in CBLAS.
// Other strided views are gathered in logical row order before the call.
func layout(t *tensor.Tensor) (*tensor.Tensor, C.int, C.int) {
	rows, cols := t.Shape()[0], t.Shape()[1]
	s := t.Strides()
	if s[1] == 1 && s[0] >= cols && s[0] <= math.MaxInt32 {
		return t, 0, C.int(s[0])
	}
	if s[0] == 1 && s[1] >= rows && s[1] <= math.MaxInt32 {
		return t, 1, C.int(s[1])
	}
	return t.Contiguous(), 0, C.int(cols)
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
	a, ta, lda := layout(a)
	b, tb, ldb := layout(b)
	var ap, bp, cp unsafe.Pointer
	var f64 C.int
	if out.Dtype() == tensor.F64 {
		f64 = 1
		ap = unsafe.Pointer(&a.Storage().F64()[a.Offset()])
		bp = unsafe.Pointer(&b.Storage().F64()[b.Offset()])
		cp = unsafe.Pointer(&out.Storage().F64()[0])
	} else {
		ap = unsafe.Pointer(&a.Storage().F32()[a.Offset()])
		bp = unsafe.Pointer(&b.Storage().F32()[b.Offset()])
		cp = unsafe.Pointer(&out.Storage().F32()[0])
	}
	C.host_blas_product(f64, C.int(m), C.int(k), C.int(n), ta, lda, ap, tb, ldb, bp, cp)
}
