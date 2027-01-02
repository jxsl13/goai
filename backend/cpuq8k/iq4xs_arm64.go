//go:build cgo && (darwin || linux) && !goai_iq4q8

package cpuq8k

/*
#include <arm_neon.h>
#include <string.h>

// Mirror dotIQ4XSBlockNeon. Decode 16 nonlinear weights once for
// four prompt rows. Keep four pairs of FP64 sums per row, reducing
// them only at the end of each 256-weight block.
static void iq4xs_batch(const double *x, const uint8_t *raw, float *out, int rows, int n, int k,
                        int lo, int hi) {
  const int8x16_t table = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};
  // Keep the 8 KiB activation slice for one block hot across channels.
  // Each partial sum still visits the blocks in their original order.
  for (int r = 0; r < rows; r += 4) {
    for (int start = lo; start < hi;) {
      int end = hi - start > 32 ? start + 32 : hi;
      double sum[32][4] = {0};
      for (int b = 0; b < k / 256; b++) {
        for (int i = start; i < end; i++) {
          const uint8_t *p = raw + ((size_t)i * (k / 256) + b) * 136;
          __fp16 d;
          memcpy(&d, p, 2);
          int h = p[2] | (p[3] << 8);
          float64x2_t a[4][4] = {0};
          for (int s = 0; s < 8; s++) {
            int low = (p[4 + s / 2] >> (4 * (s % 2))) & 15;
            int high = (h >> (2 * s)) & 3;
            float scale = (float)d * ((low | (high << 4)) - 32);
            uint8x16_t q = vld1q_u8(p + 8 + s * 16);
#pragma unroll
            for (int t = 0; t < 2; t++) {
              int8x16_t v = vqtbl1q_s8(table, t ? vshrq_n_u8(q, 4) : vandq_u8(q, vdupq_n_u8(15)));
              int16x8_t u[2] = {vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v)};
#pragma unroll
              for (int j = 0; j < 4; j++) {
                int32x4_t z = vmovl_s16(j % 2 ? vget_high_s16(u[j / 2]) : vget_low_s16(u[j / 2]));
                float32x4_t w = vmulq_n_f32(vcvtq_f32_s32(z), scale);
                float64x2_t l = vcvt_f64_f32(vget_low_f32(w)), m = vcvt_high_f64_f32(w);
#pragma unroll
                for (int y = 0; y < 4; y++) {
                  const double *src = x + (size_t)(r + y) * k + b * 256 + s * 32 + t * 16 + j * 4;
                  a[y][j % 2 * 2] = vfmaq_f64(a[y][j % 2 * 2], l, vld1q_f64(src));
                  a[y][j % 2 * 2 + 1] = vfmaq_f64(a[y][j % 2 * 2 + 1], m, vld1q_f64(src + 2));
                }
              }
            }
          }
          for (int y = 0; y < 4; y++) {
            sum[i - start][y] +=
                vaddvq_f64(vaddq_f64(vaddq_f64(a[y][0], a[y][2]), vaddq_f64(a[y][1], a[y][3])));
          }
        }
      }
      for (int i = start; i < end; i++)
        for (int y = 0; y < 4 && r + y < rows; y++)
          out[(size_t)(r + y) * n + i] = sum[i - start][y];
      start = end;
    }
  }
}
*/
import "C"

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var iqInputPool = sync.Pool{New: func() any { return new([]float64) }}

func iqBatch(x *tensor.Tensor, raw []byte, n, k int) (*tensor.Tensor, error) {
	rows := x.Shape()[0]
	if rows < 4 || n <= 0 || n > math.MaxInt32 || k <= 0 || k > math.MaxInt32 ||
		k%256 != 0 || k != x.Shape()[1] || len(raw) != n*(k/256)*136 {
		return nil, backend.ErrQuantUnsupported
	}
	x = x.Contiguous()
	// Widen once for every output channel. Zero padding keeps all four
	// input loads valid in a partial final tile.
	size := ((rows + 3) &^ 3) * k
	var in []float64
	if size <= 1<<19 {
		scratch := iqInputPool.Get().(*[]float64)
		defer iqInputPool.Put(scratch)
		if cap(*scratch) < size {
			*scratch = make([]float64, size)
		}
		in = (*scratch)[:size]
		clear(in[rows*k:])
	} else {
		in = make([]float64, size)
	}
	for i, v := range x.Storage().F32()[x.Offset():][:rows*k] {
		in[i] = float64(v)
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, n})
	dst := out.Storage().F32()
	project := func(lo, hi int) {
		C.iq4xs_batch((*C.double)(&in[0]), (*C.uint8_t)(&raw[0]), (*C.float)(&dst[0]), C.int(rows), C.int(n), C.int(k), C.int(lo), C.int(hi))
	}
	workers := min(parallel.Workers(), runtime.GOMAXPROCS(0))
	const tile = 32
	if workers == 1 || n <= tile*workers {
		parallel.Rows(n, project)
	} else {
		// Let faster cores take more tiles. A worker owns every prompt
		// row of its channels, so no partial sums cross worker boundaries.
		var next atomic.Int64
		parallel.Rows(workers, func(_, _ int) {
			for {
				lo := int(next.Add(tile)) - tile
				if lo >= n {
					return
				}
				project(lo, min(n, lo+tile))
			}
		})
	}
	// The row fallback owns exceptional values and their payloads.
	for _, v := range dst {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return nil, backend.ErrQuantUnsupported
		}
	}
	return out, nil
}
