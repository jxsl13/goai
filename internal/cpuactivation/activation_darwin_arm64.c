//go:build darwin && arm64 && cgo

#include <arm_neon.h>

#pragma clang fp contract(off)
// Match the reduction, polynomial, and rounding order of the ARM64 scalar exponential.
static inline float64x2_t goai_exp_negative_pair(float64x2_t x) {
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
  return exponential;
}

static inline float32x2_t qwen_sigmoid_pair(float32x2_t x) {
  float64x2_t exp = goai_exp_negative_pair(vcvt_f64_f32(x));
  float64x2_t one = vdupq_n_f64(1.0);
  return vcvt_f32_f64(vdivq_f64(one, vaddq_f64(one, exp)));
}

static inline float32x4_t qwen_sigmoid(float32x4_t x) {
  float32x2_t lo = qwen_sigmoid_pair(vget_low_f32(x));
  float32x2_t hi = qwen_sigmoid_pair(vget_high_f32(x));
  return vcombine_f32(lo, hi);
}

static inline float32x4_t qwen_silu(float32x4_t x) {
  return vmulq_f32(x, qwen_sigmoid(x));
}

static inline uint32x4_t qwen_finite_range(float32x4_t x) {
  return vcleq_f32(vabsq_f32(x), vdupq_n_f32(600));
}

// Weights are channel-major on disk; vld4 loads one vector for each tap.
// Match the ARM64 reference's first multiply, ordered FMAs and SiLU rounding.
int goai_qwen_conv4(float *out, const float *input, const float *weights,
                   const float *history, int width, int n) {
  for (int i = 0; i < n; i += 4) {
    float32x4x4_t w = vld4q_f32(weights + 4*i);
    float32x4_t sum = vmulq_f32(w.val[3], vld1q_f32(input + i));
    sum = vfmaq_f32(sum, w.val[0], vld1q_f32(history + i));
    sum = vfmaq_f32(sum, w.val[1], vld1q_f32(history + width + i));
    sum = vfmaq_f32(sum, w.val[2], vld1q_f32(history + 2*width + i));
    if (!vminvq_u32(qwen_finite_range(sum)))
      return i;
    vst1q_f32(out + i, qwen_silu(sum));
  }
  return n;
}

static inline int qwen_apply_gate(float *out, const float *gate, int n, int silu) {
  for (int i = 0; i < n; i += 4) {
    float32x4_t x = vld1q_f32(gate + i);
    if (!vminvq_u32(qwen_finite_range(x)))
      return i;
    vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), silu ? qwen_silu(x) : qwen_sigmoid(x)));
  }
  return n;
}

int goai_qwen_apply_gate(float *out, const float *gate, int n) {
  return qwen_apply_gate(out, gate, n, 1);
}

int goai_qwen_apply_sigmoid(float *out, const float *gate, int n) {
  return qwen_apply_gate(out, gate, n, 0);
}

static inline float64x2_t silu_f64_pair(float64x2_t x) {
  return vdivq_f64(x, vaddq_f64(vdupq_n_f64(1.0), goai_exp_negative_pair(x)));
}

int goai_swiglu_f64(float *gate, const float *up, int n) {
  uint32x4_t valid = vdupq_n_u32(UINT32_MAX);
  for (int i = 0; i < n; i += 4)
    valid = vandq_u32(
        valid, vcleq_f32(vabsq_f32(vld1q_f32(gate + i)), vdupq_n_f32(600)));
  if (!vminvq_u32(valid))
    return 0;
  for (int i = 0; i < n; i += 4) {
    float32x4_t x = vld1q_f32(gate + i);
    float32x2_t lo = vcvt_f32_f64(silu_f64_pair(vcvt_f64_f32(vget_low_f32(x))));
    float32x2_t hi = vcvt_f32_f64(silu_f64_pair(vcvt_high_f64_f32(x)));
    vst1q_f32(gate + i, vmulq_f32(vcombine_f32(lo, hi), vld1q_f32(up + i)));
  }
  return 1;
}

// Keep subtraction and the stored result in float32, as in the Go softmax.
int goai_shifted_exp(float *scores, float peak, int n) {
  for (int i = 0; i < n; i += 4) {
    float32x4_t x = vsubq_f32(vdupq_n_f32(peak), vld1q_f32(scores+i));
    if (!vminvq_u32(qwen_finite_range(x)))
      return i;
    float64x2_t lo = goai_exp_negative_pair(vcvt_f64_f32(vget_low_f32(x)));
    float64x2_t hi = goai_exp_negative_pair(vcvt_high_f64_f32(x));
    vst1q_f32(scores+i, vcvt_high_f32_f64(vcvt_f32_f64(lo), hi));
  }
  return n;
}
