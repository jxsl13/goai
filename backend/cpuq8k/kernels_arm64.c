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
static inline float32x4_t dot_q4_tile(const q8k_activation *x,
                                      const q4_tile *w) {
  int32x4_t sum = vdupq_n_s32(0), off = vdupq_n_s32(0);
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
    off = vmlaq_n_s32(off, unsigned_scales(w->min[2 * h]), x->sums[2 * h]);
    off = vmlaq_n_s32(off, unsigned_scales(w->min[2 * h + 1]),
                      x->sums[2 * h + 1]);
  }
  return vmulq_n_f32(vfmsq_f32(vmulq_f32(half_scales(w->d), vcvtq_f32_s32(sum)),
                               half_scales(w->dm), vcvtq_f32_s32(off)),
                     x->scale);
}
static inline float32x4_t dot_q6_tile(const q8k_activation *x,
                                      const q6_tile *w) {
  int32x4_t sum = vdupq_n_s32(0);
  for (int h = 0; h < 16; ++h) {
    int8x16_t xx = vld1q_s8(x->qs + 16 * h);
    int32x4_t v = vdotq_laneq_s32(vdupq_n_s32(0), vld1q_s8(w->q[h][0]), xx, 0);
    v = vdotq_laneq_s32(v, vld1q_s8(w->q[h][1]), xx, 1);
    v = vdotq_laneq_s32(v, vld1q_s8(w->q[h][2]), xx, 2);
    v = vdotq_laneq_s32(v, vld1q_s8(w->q[h][3]), xx, 3);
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
