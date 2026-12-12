// go:build cgo && !goexperiment.simd

#include "kernels.h"
#include <arm_neon.h>

#pragma clang fp contract(off)
// Match the reduction, polynomial, and rounding order of the CPU SiLU kernel.
static inline float64x2_t q8k_silu_pair(float64x2_t x) {
  const float64x2_t one = vdupq_n_f64(1.0);
  float64x2_t negative = vnegq_f64(x);
  uint64x2_t sign = vandq_u64(vreinterpretq_u64_f64(negative),
                              vdupq_n_u64(UINT64_C(0x8000000000000000)));
  float64x2_t half = vreinterpretq_f64_u64(
      vorrq_u64(sign, vdupq_n_u64(UINT64_C(0x3fe0000000000000))));
  int64x2_t e = vcvtq_s64_f64(vfmsq_n_f64(half, x, 1.44269504088896338700e+00));
  float64x2_t ef = vcvtq_f64_s64(e);
  float64x2_t high = vfmsq_n_f64(negative, ef, 6.93147180369123816490e-01);
  float64x2_t low = vmulq_n_f64(ef, 1.90821492927058770002e-10);
  float64x2_t r = vsubq_f64(high, low);
  float64x2_t square = vmulq_f64(r, r);
  float64x2_t p = vfmaq_n_f64(vdupq_n_f64(-1.65339022054652515390e-06), square,
                              4.13813679705723846039e-08);
  p = vfmaq_f64(vdupq_n_f64(6.61375632143793436117e-05), square, p);
  p = vfmaq_f64(vdupq_n_f64(-2.77777777770155933842e-03), square, p);
  p = vfmaq_f64(vdupq_n_f64(1.66666666666666657415e-01), square, p);
  float64x2_t delta = vfmsq_f64(r, square, p);
  float64x2_t ratio =
      vdivq_f64(vmulq_f64(r, delta), vsubq_f64(vdupq_n_f64(2.0), delta));
  float64x2_t reduced = vaddq_f64(vsubq_f64(high, vsubq_f64(low, ratio)), one);
  float64x2_t exponential = vreinterpretq_f64_s64(
      vaddq_s64(vreinterpretq_s64_f64(reduced), vshlq_n_s64(e, 52)));
  exponential = vbslq_f64(vcltq_f64(vabsq_f64(x), vdupq_n_f64(0x1p-28)),
                          vsubq_f64(one, x), exponential);
  return vdivq_f64(x, vaddq_f64(one, exponential));
}

int q8k_swiglu(float *gate, const float *up, int n) {
  uint32x4_t valid = vdupq_n_u32(UINT32_MAX);
  for (int i = 0; i < n; i += 4)
    valid = vandq_u32(
        valid, vcleq_f32(vabsq_f32(vld1q_f32(gate + i)), vdupq_n_f32(600)));
  if (!vminvq_u32(valid))
    return 0;
  for (int i = 0; i < n; i += 4) {
    float32x4_t x = vld1q_f32(gate + i);
    float32x2_t lo = vcvt_f32_f64(q8k_silu_pair(vcvt_f64_f32(vget_low_f32(x))));
    float32x2_t hi = vcvt_f32_f64(q8k_silu_pair(vcvt_high_f64_f32(x)));
    vst1q_f32(gate + i, vmulq_f32(vcombine_f32(lo, hi), vld1q_f32(up + i)));
  }
  return 1;
}
