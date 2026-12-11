//go:build cgo && !goexperiment.simd

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

// Match the ARM64 math.Exp reduction, polynomial, and rounding order.
// The caller bounds |x| to 600, keeping the exponent adjustment normal.
static inline float64x2_t exp_pair(float64x2_t x) {
    const float64x2_t one = vdupq_n_f64(1.0);
    uint64x2_t signs = vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(UINT64_C(0x8000000000000000)));
    float64x2_t half = vreinterpretq_f64_u64(vorrq_u64(signs, vdupq_n_u64(UINT64_C(0x3fe0000000000000))));
    int64x2_t ki = vcvtq_s64_f64(vfmaq_n_f64(half, x, 1.44269504088896338700));
    float64x2_t k = vcvtq_f64_s64(ki);
    float64x2_t hi = vfmsq_n_f64(x, k, 6.93147180369123816490e-01);
    float64x2_t lo = vmulq_n_f64(k, 1.90821492927058770002e-10);
    float64x2_t r = vsubq_f64(hi, lo);
    float64x2_t t = vmulq_f64(r, r);
    float64x2_t p = vfmaq_n_f64(vdupq_n_f64(-1.65339022054652515390e-06), t, 4.13813679705723846039e-08);
    p = vfmaq_f64(vdupq_n_f64(6.61375632143793436117e-05), t, p);
    p = vfmaq_f64(vdupq_n_f64(-2.77777777770155933842e-03), t, p);
    p = vfmaq_f64(vdupq_n_f64(1.66666666666666657415e-01), t, p);
    float64x2_t c = vfmsq_f64(r, t, p);
    float64x2_t fraction = vdivq_f64(vmulq_f64(r, c), vsubq_f64(vdupq_n_f64(2.0), c));
    float64x2_t y = vsubq_f64(one, vsubq_f64(vsubq_f64(lo, fraction), hi));
    uint64x2_t scaled = vaddq_u64(vreinterpretq_u64_f64(y), vreinterpretq_u64_s64(vshlq_n_s64(ki, 52)));
    return vbslq_f64(vcltq_f64(vabsq_f64(x), vdupq_n_f64(0x1p-28)), vaddq_f64(one, x), vreinterpretq_f64_u64(scaled));
}

static inline float64x2_t silu_pair(float32x2_t in) {
    float64x2_t g = vcvt_f64_f32(in);
    return vdivq_f64(g, vaddq_f64(vdupq_n_f64(1.0), exp_pair(vnegq_f64(g))));
}

// Validate before writing so the caller can apply scalar SiLU to a rejected range.
int q8k_swiglu64(float *gate, const float *up, size_t n) {
    const float32x4_t limit = vdupq_n_f32(600);
    uint32x4_t valid = vdupq_n_u32(UINT32_MAX);
    for (size_t i = 0; i < n; i += 4) {
        valid = vandq_u32(valid, vcleq_f32(vabsq_f32(vld1q_f32(gate + i)), limit));
    }
    if (!vminvq_u32(valid)) {
        return 0;
    }
    for (size_t i = 0; i < n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x2_t low = vcvt_f32_f64(silu_pair(vget_low_f32(g)));
        float32x4_t y = vcvt_high_f32_f64(low, silu_pair(vget_high_f32(g)));
        vst1q_f32(gate + i, vmulq_f32(y, vld1q_f32(up + i)));
    }
    return 1;
}
