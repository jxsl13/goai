//go:build q8k && cgo && (darwin || linux)

#include "kernels.h"
#include <arm_neon.h>
#include <string.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
static int feature(const char *name) {
  int supported = 0;
  size_t size = sizeof(supported);
  return sysctlbyname(name, &supported, &size, NULL, 0) == 0 && supported != 0;
}
int q8k_available(void) {
  return feature("hw.optional.arm.FEAT_DotProd") &&
         feature("hw.optional.arm.FEAT_FP16");
}
#else
#include <asm/hwcap.h>
#include <sys/auxv.h>
int q8k_available(void) {
  unsigned long flags = getauxval(AT_HWCAP);
  return (flags & HWCAP_ASIMDDP) && (flags & HWCAP_ASIMDHP) &&
         (flags & HWCAP_FPHP);
}
#endif
static inline float32x4_t half_scales(const uint16_t *p) {
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}
static inline int32x4_t unsigned_scales(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return vreinterpretq_s32_u32(
      vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(v))))));
}
static inline int32x4_t signed_scales(const int8_t *p) {
  int32_t v;
  memcpy(&v, p, 4);
  return vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(v)))));
}
// Split signed 16-bit activation sums into signed low and high bytes.
// The rounded high byte compensates for interpreting the low byte as signed.
static inline int32x4_t q4_minimum_sum(const q8k_activation *x,
                                       const q4_tile *w) {
  int16x8_t sums = vld1q_s16(x->sums);
  int8x8_t lo = vmovn_s16(sums), hi = vrshrn_n_s16(sums, 8);
  int8x16_t m0 = vld1q_s8(&w->minimum.dot[0][0][0]),
            m1 = vld1q_s8(&w->minimum.dot[1][0][0]);
  int32x4_t low = vdotq_lane_s32(vdupq_n_s32(0), m0, lo, 0);
  low = vdotq_lane_s32(low, m1, lo, 1);
  int32x4_t high = vdotq_lane_s32(vdupq_n_s32(0), m0, hi, 0);
  high = vdotq_lane_s32(high, m1, hi, 1);
  return vaddq_s32(low, vshlq_n_s32(high, 8));
}

static inline float32x4_t dot_q4_tile(const q8k_activation *x,
                                      const q4_tile *w) {
  int32x4_t sum = vdupq_n_s32(0);
  for (int h = 0; h < 4; ++h) {
    int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
#pragma clang loop unroll(full)
    for (int l = 0; l < 2; ++l) {
      int8x16_t xl = vld1q_s8(x->qs + h * 64 + 16 * l);
      int8x16_t xh = vld1q_s8(x->qs + h * 64 + 32 + 16 * l);
// The lane number is an immediate operand of SDOT.
#define QDOT4(j)                                                               \
  {                                                                            \
    uint8x16_t z = vld1q_u8(w->q[h][4 * l + (j)]);                             \
    a = vdotq_laneq_s32(a, vreinterpretq_s8_u8(vandq_u8(z, vdupq_n_u8(15))),   \
                        xl, (j));                                              \
    b = vdotq_laneq_s32(b, vreinterpretq_s8_u8(vshrq_n_u8(z, 4)), xh, (j));    \
  }
      QDOT4(0);
      QDOT4(1);
      QDOT4(2);
      QDOT4(3);
#undef QDOT4
    }
    sum = vmlaq_s32(sum, a, unsigned_scales(w->scale[2 * h]));
    sum = vmlaq_s32(sum, b, unsigned_scales(w->scale[2 * h + 1]));
  }
  return vmulq_n_f32(vfmsq_f32(vmulq_f32(half_scales(w->d), vcvtq_f32_s32(sum)),
                               half_scales(w->dm),
                               vcvtq_f32_s32(q4_minimum_sum(x, w))),
                     x->scale);
}
static inline float32x4_t dot_q6_tile(const q8k_activation *x,
                                      const q6_tile *w) {
  int32x4_t sum = vdupq_n_s32(0);
  for (int h = 0; h < 16; ++h) {
    int8x16_t xx = vld1q_s8(x->qs + 16 * h);
    uint8x16_t a = vld1q_u8(w->q[h][0]), b = vld1q_u8(w->q[h][1]),
               c = vld1q_u8(w->q[h][2]);
    // Shift-insert retains the low two bits of each preceding vector.
    // Sign-extend the reconstructed six-bit value for the fourth dot.
    int8x16_t tail = vreinterpretq_s8_u8(vsliq_n_u8(a, vsliq_n_u8(b, c, 2), 2));
    int32x4_t v = vdotq_laneq_s32(vdupq_n_s32(0),
                                  vshrq_n_s8(vreinterpretq_s8_u8(a), 2), xx, 0);
    v = vdotq_laneq_s32(v, vshrq_n_s8(vreinterpretq_s8_u8(b), 2), xx, 1);
    v = vdotq_laneq_s32(v, vshrq_n_s8(vreinterpretq_s8_u8(c), 2), xx, 2);
    v = vdotq_laneq_s32(v, vshrq_n_s8(vshlq_n_s8(tail, 2), 2), xx, 3);
    sum = vmlaq_s32(sum, v, signed_scales(w->scale[h]));
  }
  return vmulq_f32(vmulq_n_f32(half_scales(w->d), x->scale),
                   vcvtq_f32_s32(sum));
}
void q8k_matvec(int q6, const uint8_t *weights, const q8k_activation *x,
                float *dst, int tiles, int blocks) {
  for (int i = 0; i < tiles; ++i) {
    float32x4_t sum = vdupq_n_f32(0);
    if (q6) {
      const q6_tile *w = (const q6_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = vaddq_f32(sum, dot_q6_tile(x + j, w + j));
    } else {
      const q4_tile *w = (const q4_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = vaddq_f32(sum, dot_q4_tile(x + j, w + j));
    }
    vst1q_f32(dst + 4 * i, sum);
  }
}

static inline int8x16_t quantize16(const float *x, float scale) {
  int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x), scale));
  int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 4), scale));
  int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 8), scale));
  int32x4_t d = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 12), scale));
  int16x8_t lo = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
  int16x8_t hi = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
  return vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi));
}

int q8k_quantize(const float *x, q8k_activation *dst, int blocks) {
  for (int b = 0; b < blocks; ++b, x += 256) {
    // Independent min/max chains allow four vectors to be reduced together.
    // FMIN and FMAX propagate NaNs to q8k_multiplier.
    float32x4_t lows[4], highs[4];
    for (int lane = 0; lane < 4; ++lane)
      lows[lane] = highs[lane] = vdupq_n_f32(0);
    for (int i = 0; i < 256; i += 16) {
      for (int lane = 0; lane < 4; ++lane) {
        float32x4_t v = vld1q_f32(x + i + 4 * lane);
        lows[lane] = vminq_f32(lows[lane], v);
        highs[lane] = vmaxq_f32(highs[lane], v);
      }
    }
    float32x4_t lo =
        vminq_f32(vminq_f32(lows[0], lows[1]), vminq_f32(lows[2], lows[3]));
    float32x4_t hi =
        vmaxq_f32(vmaxq_f32(highs[0], highs[1]), vmaxq_f32(highs[2], highs[3]));
    float multiplier;
    if (!q8k_multiplier(x, vminvq_f32(lo), vmaxvq_f32(hi), &multiplier))
      return 0;
    if (multiplier == 0) {
      memset(dst + b, 0, sizeof(*dst));
      continue;
    }
    dst[b].scale = 1.0f / multiplier;
    for (int group = 0; group < 8; ++group) {
      int first = 32 * group;
      int8x16_t loq = quantize16(x + first, multiplier);
      int8x16_t hiq = quantize16(x + first + 16, multiplier);
      vst1q_s8(dst[b].qs + first, loq);
      vst1q_s8(dst[b].qs + first + 16, hiq);
      dst[b].sums[group] = vaddlvq_s8(loq) + vaddlvq_s8(hiq);
    }
  }
  return 1;
}
