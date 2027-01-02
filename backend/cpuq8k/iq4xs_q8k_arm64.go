//go:build cgo && (darwin || linux) && goai_iq4q8

package cpuq8k

/*
#include "kernels.h"
#include <arm_neon.h>
#include <string.h>

// Decode a nonlinear weight group once for all active rows.
// 256 * 127 * 128 * 32 fits in a signed 32-bit accumulator.
static inline __attribute__((always_inline)) void iq8_tile(const q8k_activation *x,
                                                           const uint8_t *raw, float *out,
                                                           int count, int n, int blocks, int lo,
                                                           int hi) {
  const int8x16_t table = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};

  for (int i = lo; i < hi; i++) {
    float sums[8] = {0};
    for (int b = 0; b < blocks; b++) {
      const uint8_t *p = raw + ((size_t)i * blocks + b) * 136;
      __fp16 d;
      memcpy(&d, p, 2);
      int h = p[2] | (p[3] << 8);
      int32x4_t acc[8] = {0};
      for (int s = 0; s < 8; s++) {
        int low = (p[4 + s / 2] >> (4 * (s % 2))) & 15;
        int high = (h >> (2 * s)) & 3;
        int scale = (low | (high << 4)) - 32;
        uint8x16_t q = vld1q_u8(p + 8 + s * 16);
        int8x16_t l = vqtbl1q_s8(table, vandq_u8(q, vdupq_n_u8(15)));
        int8x16_t u = vqtbl1q_s8(table, vshrq_n_u8(q, 4));
#pragma unroll
        for (int y = 0; y < count; y++) {
          const int8_t *src = x[(size_t)y * blocks + b].qs + s * 32;
          int32x4_t v = vdotq_s32(vdupq_n_s32(0), l, vld1q_s8(src));
          v = vdotq_s32(v, u, vld1q_s8(src + 16));
          acc[y] = vmlaq_n_s32(acc[y], v, scale);
        }
      }
      for (int y = 0; y < count; y++)
        sums[y] = fmaf((float)d * x[(size_t)y * blocks + b].scale, (float)vaddvq_s32(acc[y]), sums[y]);
    }
    for (int y = 0; y < count; y++)
      out[(size_t)y * n + i] = sums[y];
  }
}

static void iq8_batch(const q8k_activation *x, const uint8_t *raw, float *out, int rows, int n,
                      int blocks, int lo, int hi) {
  for (int width = 8; width; width /= 2) {
    while (rows >= width) {
      switch (width) {
      case 8:
        iq8_tile(x, raw, out, 8, n, blocks, lo, hi);
        break;
      case 4:
        iq8_tile(x, raw, out, 4, n, blocks, lo, hi);
        break;
      case 2:
        iq8_tile(x, raw, out, 2, n, blocks, lo, hi);
        break;
      case 1:
        iq8_tile(x, raw, out, 1, n, blocks, lo, hi);
        break;
      }
      x += (size_t)width * blocks;
      out += (size_t)width * n;
      rows -= width;
    }
  }
}
*/
import "C"

import (
	"math"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// iqBatch uses the same Q8_K rounding for single-row decode and prefill.
// Every row visits the same weight blocks in the same order.
func iqBatch(x *tensor.Tensor, raw []byte, n, k int) (*tensor.Tensor, error) {
	rows := x.Shape()[0]
	if rows < 1 || rows > shortI8MMPrefillRows || n <= 0 || n > math.MaxInt32 ||
		k <= 0 || k > math.MaxInt32 || k%256 != 0 || k != x.Shape()[1] ||
		len(raw) != n*(k/256)*136 {
		return nil, backend.ErrQuantUnsupported
	}
	x = x.Contiguous()
	src := x.Storage().F32()[x.Offset():][:rows*k]
	a := activations.Get().(*activationRow)
	defer activations.Put(a)
	blocks := k / 256
	if !a.quantize(src) {
		return nil, backend.ErrQuantUnsupported
	}
	act := *a
	out := tensor.New(tensor.F32, tensor.Shape{rows, n})
	dst := out.Storage().F32()
	// Each worker computes all prompt rows for its output channels.
	const channels = 64
	var next atomic.Int64
	parallel.Rows((n+channels-1)/channels, func(_, _ int) {
		for {
			lo := int(next.Add(channels)) - channels
			if lo >= n {
				return
			}
			C.iq8_batch(&act[0], (*C.uint8_t)(&raw[0]), (*C.float)(&dst[0]), C.int(rows),
				C.int(n), C.int(blocks), C.int(lo), C.int(min(n, lo+channels)))
		}
	})
	for _, v := range dst {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return nil, backend.ErrQuantUnsupported
		}
	}
	return out, nil
}
