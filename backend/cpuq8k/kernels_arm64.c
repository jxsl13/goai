//go:build cgo && (darwin || linux)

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
// Each group has four low and four high scales. TBL widens the selected
// bytes directly into the output lanes, zeroing the other three bytes.
static inline uint8x16_t q4_scales(const q4_tile *w, int h) {
  const uint8_t *scale = (const uint8_t *)&w->scale;
  return vcombine_u8(vld1_u8(scale + 8*h), vdup_n_u8(0));
}

static inline int32x4_t q4_lanes(uint8x16_t scales, int a, int b, int c, int d) {
  const uint8x16_t lanes = {a,255,255,255, b,255,255,255,
                            c,255,255,255, d,255,255,255};
  return vreinterpretq_s32_u8(vqtbl1q_u8(scales, lanes));
}

static inline int32x4_t signed_scales(const int8_t *p) {
  int32_t v;
  memcpy(&v, p, 4);
  return vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(v)))));
}
static inline int32x4_t q4_minimum_sum(const q8k_activation *x,
                                       const q4_tile *w) {
  int8x8_t lo = vld1_s8(x->sums), hi = vld1_s8(x->sums + 8);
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
    uint8x16_t scales = q4_scales(w, h);
    sum = vmlaq_s32(sum, a, q4_lanes(scales, 0, 1, 2, 3));
    sum = vmlaq_s32(sum, b, q4_lanes(scales, 4, 5, 6, 7));
  }
  return vmulq_n_f32(vfmsq_f32(vmulq_f32(half_scales(w->d), vcvtq_f32_s32(sum)),
                               half_scales(w->dm),
                               vcvtq_f32_s32(q4_minimum_sum(x, w))),
                     x->scale);
}
static inline int32x4_t dot_q6_group(const int8_t *x,
                                    const uint8_t q[3][16]) {
  int8x16_t xx = vld1q_s8(x);
  uint8x16_t a = vld1q_u8(q[0]), b = vld1q_u8(q[1]),
             c = vld1q_u8(q[2]);
  // Shift-insert retains the low two bits of each preceding vector.
  // Sign-extend the reconstructed six-bit value for the fourth dot.
  int8x16_t tail = vreinterpretq_s8_u8(vsliq_n_u8(a, vsliq_n_u8(b, c, 2), 2));
  int32x4_t v = vdotq_laneq_s32(vdupq_n_s32(0),
                                vshrq_n_s8(vreinterpretq_s8_u8(a), 2), xx, 0);
  v = vdotq_laneq_s32(v, vshrq_n_s8(vreinterpretq_s8_u8(b), 2), xx, 1);
  v = vdotq_laneq_s32(v, vshrq_n_s8(vreinterpretq_s8_u8(c), 2), xx, 2);
  v = vdotq_laneq_s32(v, vshrq_n_s8(vshlq_n_s8(tail, 2), 2), xx, 3);
  return v;
}

// Each signed scale contributes its low byte and three copies of its
// sign byte. The second half of the table holds the sign bytes.
static inline int32x4_t q6_scales(int8x16x2_t table, int start) {
  const uint8x16_t lanes = {0,16,16,16, 1,17,17,17, 2,18,18,18, 3,19,19,19};
  return vreinterpretq_s32_s8(vqtbl2q_s8(table, vaddq_u8(lanes, vdupq_n_u8(start))));
}

static inline float32x4_t dot_q6_tile(const q8k_activation *x,
                                     const q6_tile *w) {
  int32x4_t sum = vdupq_n_s32(0);
  for (int h = 0; h < 4; ++h) {
    const q6_subgroups *groups = &w->groups[h];
    const int8_t *src = x->qs + 64 * h;
    int8x16_t scales = vld1q_s8(groups->scale);
    int8x16x2_t table = {{scales, vshrq_n_s8(scales, 7)}};
    sum = vmlaq_s32(sum, dot_q6_group(src, groups->q[0]), q6_scales(table, 0));
    sum = vmlaq_s32(sum, dot_q6_group(src + 16, groups->q[1]), q6_scales(table, 4));
    sum = vmlaq_s32(sum, dot_q6_group(src + 32, groups->q[2]), q6_scales(table, 8));
    sum = vmlaq_s32(sum, dot_q6_group(src + 48, groups->q[3]), q6_scales(table, 12));
  }
  return vmulq_f32(vmulq_n_f32(half_scales(w->d), x->scale), vcvtq_f32_s32(sum));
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
    int16_t subgroup_sums[8];
    for (int group = 0; group < 8; ++group) {
      int first = 32 * group;
      int8x16_t loq = quantize16(x + first, multiplier);
      int8x16_t hiq = quantize16(x + first + 16, multiplier);
      vst1q_s8(dst[b].qs + first, loq);
      vst1q_s8(dst[b].qs + first + 16, hiq);
      subgroup_sums[group] = vaddlvq_s8(loq) + vaddlvq_s8(hiq);
    }
    // The rounded high byte compensates for treating the low byte as signed.
    int16x8_t sums = vld1q_s16(subgroup_sums);
    vst1q_s8(dst[b].sums, vcombine_s8(vmovn_s16(sums), vrshrn_n_s16(sums, 8)));
  }
  return 1;
}

#ifdef GOAI_Q8K_I8MM
int q8k_has_i8mm(void) {
#ifdef __APPLE__
  return feature("hw.optional.arm.FEAT_I8MM");
#else
  return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#endif
}

#ifdef __clang__
#define I8MM __attribute__((target("i8mm")))
#else
#define I8MM __attribute__((target("+i8mm")))
#endif

static inline int8x16_t activation_pair(const int8_t *a, const int8_t *b) {
  return vcombine_s8(vld1_s8(a), vld1_s8(b));
}

void q8k_pack_i8mm_input(int8_t *packed, const q8k_activation *x,
                         int blocks, int rows) {
  for (int row = 0; row + 1 < rows; row += 2) {
    for (int b = 0; b < blocks; ++b) {
      const q8k_activation *x0 = x + (size_t)row*blocks + b;
      const q8k_activation *x1 = x0 + blocks;
      for (int i = 0; i < 256; i += 8) {
        vst1q_s8(packed, activation_pair(x0->qs+i, x1->qs+i));
        packed += 16;
      }
    }
  }
}

static inline int8x16_t weight_zip(uint8x16_t a, uint8x16_t b, int high) {
  uint32x4_t u = vreinterpretq_u32_u8(a);
  uint32x4_t v = vreinterpretq_u32_u8(b);
  return vreinterpretq_s8_u32(high ? vzip2q_u32(u, v) : vzip1q_u32(u, v));
}

static inline int32x4_t repeat_pair(int32x4_t scale, int high) {
  int32x2_t pair = high ? vget_high_s32(scale) : vget_low_s32(scale);
  return vcombine_s32(pair, pair);
}

static inline int32x4_t join_pair(int32x4_t a, int32x4_t b, int high) {
  return high ? vcombine_s32(vget_high_s32(a), vget_high_s32(b))
              : vcombine_s32(vget_low_s32(a), vget_low_s32(b));
}

typedef int8x16_t q4_panel[16][4];

static inline void unpack_q4_i8mm_group(int8x16_t t[4], const q4_tile *w, int h, int j) {
  const uint8x16_t mask = vdupq_n_u8(15);
  uint8x16_t a = vld1q_u8(w->q[h][2*j]);
  uint8x16_t b = vld1q_u8(w->q[h][2*j+1]);
  uint8x16_t lo_a = vandq_u8(a, mask), lo_b = vandq_u8(b, mask);
  uint8x16_t hi_a = vshrq_n_u8(a, 4), hi_b = vshrq_n_u8(b, 4);
  t[0] = weight_zip(lo_a, lo_b, 0);
  t[1] = weight_zip(lo_a, lo_b, 1);
  t[2] = weight_zip(hi_a, hi_b, 0);
  t[3] = weight_zip(hi_a, hi_b, 1);
}

static inline void unpack_q6_i8mm_group(int8x16_t t[4], const q6_tile *w, int h) {
  uint8x16_t a = vld1q_u8(Q6_CODES(w, h)[0]);
  uint8x16_t b = vld1q_u8(Q6_CODES(w, h)[1]);
  uint8x16_t c = vld1q_u8(Q6_CODES(w, h)[2]);
  int8x16_t tail = vreinterpretq_s8_u8(vsliq_n_u8(a, vsliq_n_u8(b, c, 2), 2));
  uint8x16_t q0 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(a), 2));
  uint8x16_t q1 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(b), 2));
  uint8x16_t q2 = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(c), 2));
  uint8x16_t q3 = vreinterpretq_u8_s8(vshrq_n_s8(vshlq_n_s8(tail, 2), 2));
  t[0] = weight_zip(q0, q1, 0);
  t[1] = weight_zip(q0, q1, 1);
  t[2] = weight_zip(q2, q3, 0);
  t[3] = weight_zip(q2, q3, 1);
}

// Expand each block once when the prompt spans several output row tiles.
static inline void pack_q4_i8mm(q4_panel panel, const q4_tile *w) {
  for (int h = 0; h < 4; ++h)
    for (int j = 0; j < 4; ++j)
      unpack_q4_i8mm_group(panel[4*h+j], w, h, j);
}

#define I8MM_INLINE static inline I8MM __attribute__((always_inline))

I8MM_INLINE void dot_q4_pairs(const q8k_activation *x, const q4_tile *w,
                             const q4_panel panel, const int8_t *input,
                             int blocks, int pairs, float32x4_t *out) {
  int32x4_t sum01[4], sum23[4];
  for (int p = 0; p < pairs; ++p) {
    sum01[p] = vdupq_n_s32(0);
    sum23[p] = vdupq_n_s32(0);
  }
  for (int h = 0; h < 4; ++h) {
    int32x4_t lo01[4], lo23[4], hi01[4], hi23[4];
    for (int p = 0; p < pairs; ++p) {
      lo01[p] = vdupq_n_s32(0);
      lo23[p] = vdupq_n_s32(0);
      hi01[p] = vdupq_n_s32(0);
      hi23[p] = vdupq_n_s32(0);
    }
    for (int j = 0; j < 4; ++j) {
      int off = h*128+j*16;
      int8x16_t unpacked[4];
      const int8x16_t *t = unpacked;
      if (panel)
        t = panel[4*h+j];
      else
        unpack_q4_i8mm_group(unpacked, w, h, j);
      for (int p = 0; p < pairs; ++p) {
        const int8_t *src = input + (size_t)p*blocks*512 + off;
        int8x16_t lo = vld1q_s8(src), hi = vld1q_s8(src+64);
        lo01[p] = vmmlaq_s32(lo01[p], lo, t[0]);
        lo23[p] = vmmlaq_s32(lo23[p], lo, t[1]);
        hi01[p] = vmmlaq_s32(hi01[p], hi, t[2]);
        hi23[p] = vmmlaq_s32(hi23[p], hi, t[3]);
      }
    }
    // I8MM accumulates two rows for each pair of output channels.
    uint8x16_t scales = q4_scales(w, h);
    for (int p = 0; p < pairs; ++p) {
      sum01[p] = vmlaq_s32(sum01[p], lo01[p], q4_lanes(scales, 0, 1, 0, 1));
      sum23[p] = vmlaq_s32(sum23[p], lo23[p], q4_lanes(scales, 2, 3, 2, 3));
      sum01[p] = vmlaq_s32(sum01[p], hi01[p], q4_lanes(scales, 4, 5, 4, 5));
      sum23[p] = vmlaq_s32(sum23[p], hi23[p], q4_lanes(scales, 6, 7, 6, 7));
    }
  }
  float32x4_t d = half_scales(w->d), dm = half_scales(w->dm);
  for (int p = 0; p < pairs; ++p) {
    const q8k_activation *x0 = x + (size_t)2*p*blocks;
    const q8k_activation *x1 = x0+blocks;
    out[2*p] = vmulq_n_f32(vfmsq_f32(
        vmulq_f32(d, vcvtq_f32_s32(join_pair(sum01[p], sum23[p], 0))),
        dm, vcvtq_f32_s32(q4_minimum_sum(x0, w))), x0->scale);
    out[2*p+1] = vmulq_n_f32(vfmsq_f32(
        vmulq_f32(d, vcvtq_f32_s32(join_pair(sum01[p], sum23[p], 1))),
        dm, vcvtq_f32_s32(q4_minimum_sum(x1, w))), x1->scale);
  }
}

typedef struct {
  int8x16_t q[4];
  int32x4_t lo, hi;
} q6_group;

// Reuse the expanded signed scales along with the weights across row tiles.
static inline void pack_q6_i8mm(q6_group panel[16], const q6_tile *w) {
  for (int h = 0; h < 16; ++h) {
    unpack_q6_i8mm_group(panel[h].q, w, h);
    int32x4_t scale = signed_scales(Q6_SCALES(w, h));
    panel[h].lo = repeat_pair(scale, 0);
    panel[h].hi = repeat_pair(scale, 1);
  }
}

I8MM_INLINE void dot_q6_pairs(const q8k_activation *x, const q6_tile *w,
                             const q6_group *panel, const int8_t *input,
                             int blocks, int pairs, float32x4_t *out) {
  int32x4_t sum01[6], sum23[6];
  for (int p = 0; p < pairs; ++p) {
    sum01[p] = vdupq_n_s32(0);
    sum23[p] = vdupq_n_s32(0);
  }
  for (int h = 0; h < 16; ++h) {
    int8x16_t unpacked[4];
    const int8x16_t *t;
    int32x4_t scale01, scale23;
    if (panel) {
      t = panel[h].q;
      scale01 = panel[h].lo;
      scale23 = panel[h].hi;
    } else {
      unpack_q6_i8mm_group(unpacked, w, h);
      t = unpacked;
      int32x4_t scale = signed_scales(Q6_SCALES(w, h));
      scale01 = repeat_pair(scale, 0);
      scale23 = repeat_pair(scale, 1);
    }
    for (int p = 0; p < pairs; ++p) {
      const int8_t *src = input + (size_t)p*blocks*512 + 32*h;
      int8x16_t lo = vld1q_s8(src), hi = vld1q_s8(src+16);
      int32x4_t a01 = vmmlaq_s32(vdupq_n_s32(0), lo, t[0]);
      int32x4_t a23 = vmmlaq_s32(vdupq_n_s32(0), lo, t[1]);
      a01 = vmmlaq_s32(a01, hi, t[2]);
      a23 = vmmlaq_s32(a23, hi, t[3]);
      sum01[p] = vmlaq_s32(sum01[p], a01, scale01);
      sum23[p] = vmlaq_s32(sum23[p], a23, scale23);
    }
  }
  float32x4_t d = half_scales(w->d);
  for (int p = 0; p < pairs; ++p) {
    const q8k_activation *x0 = x + (size_t)2*p*blocks;
    const q8k_activation *x1 = x0+blocks;
    out[2*p] = vmulq_f32(vmulq_n_f32(d, x0->scale),
                         vcvtq_f32_s32(join_pair(sum01[p], sum23[p], 0)));
    out[2*p+1] = vmulq_f32(vmulq_n_f32(d, x1->scale),
                           vcvtq_f32_s32(join_pair(sum01[p], sum23[p], 1)));
  }
}

I8MM_INLINE void accumulate_q6(const q8k_activation *x, const q6_tile *w,
                              const q6_group *panel, const int8_t *input,
                              int blocks, int pairs, float32x4_t *acc) {
  float32x4_t z[12];
  dot_q6_pairs(x, w, panel, input, blocks, pairs, z);
  for (int i = 0; i < 2*pairs; ++i)
    acc[i] = vaddq_f32(acc[i], z[i]);
}

I8MM_INLINE void accumulate_q4(const q8k_activation *x, const q4_tile *w,
                              const q4_panel panel, const int8_t *input,
                              int blocks, int pairs, float32x4_t *acc) {
  float32x4_t z[8];
  dot_q4_pairs(x, w, panel, input, blocks, pairs, z);
  for (int i = 0; i < 2*pairs; ++i)
    acc[i] = vaddq_f32(acc[i], z[i]);
}

I8MM void q8k_matmat_i8mm(int q6, const uint8_t *weights, const q8k_activation *x,
                      const int8_t *input, float *dst, int tiles, int blocks,
                      int rows, int stride) {
  size_t pitch = (size_t)q8k_tile_bytes(q6) * blocks;
  int paired = rows & ~1;
#ifdef __APPLE__
  // A single register tile consumes each group as it is unpacked.
  // Any odd final row is handled by the single-row kernel below.
  const int direct_rows = paired <= (q6 ? 12 : 8) ? paired : 0;
  const int twelve_rows = paired == 12;
  const int wide_rows = q6 || paired >= 16;
  const int four_rows = 1;
#else
  const int direct_rows = 0;
  const int twelve_rows = 0;
  const int wide_rows = 0;
  const int four_rows = 0;
#endif
  // Keep the block accumulation order for each live output row.
  float32x4_t acc[512];
  for (int tile = 0; tile < tiles; ++tile) {
    const uint8_t *weights_tile = weights + tile*pitch;
    memset(acc, 0, paired*sizeof(acc[0]));
    for (int b = 0; b < blocks; ++b) {
      const q8k_activation *act = x + b;
      const int8_t *pair = input + (size_t)b*512;
      size_t step = (size_t)blocks*256;
      int row = 0;
      // Pass constant pair counts so the compiler can unroll each tile.
      if (q6) {
        const q6_tile *w = (const q6_tile *)weights_tile + b;
        switch (direct_rows) {
        case 2: accumulate_q6(act, w, NULL, pair, blocks, 1, acc); continue;
        case 4: accumulate_q6(act, w, NULL, pair, blocks, 2, acc); continue;
        case 6: accumulate_q6(act, w, NULL, pair, blocks, 3, acc); continue;
        case 8: accumulate_q6(act, w, NULL, pair, blocks, 4, acc); continue;
        case 10: accumulate_q6(act, w, NULL, pair, blocks, 5, acc); continue;
        case 12: accumulate_q6(act, w, NULL, pair, blocks, 6, acc); continue;
        default: break;
        }
        q6_group expanded[16];
        pack_q6_i8mm(expanded, w);
        if (wide_rows && paired >= 24) {
          for (; row + 12 <= paired; row += 12)
            accumulate_q6(act + (size_t)row*blocks, w, expanded, pair + row*step,
                          blocks, 6, acc + row);
        }
        if (wide_rows) {
          for (; row + 8 <= paired; row += 8)
            accumulate_q6(act + (size_t)row*blocks, w, expanded, pair + row*step,
                          blocks, 4, acc + row);
        }
        if (four_rows) {
          for (; row + 4 <= paired; row += 4)
            accumulate_q6(act + (size_t)row*blocks, w, expanded, pair + row*step,
                          blocks, 2, acc + row);
        }
        for (; row + 2 <= paired; row += 2)
          accumulate_q6(act + (size_t)row*blocks, w, expanded, pair + row*step,
                        blocks, 1, acc + row);
      } else {
        const q4_tile *w = (const q4_tile *)weights_tile + b;
        switch (direct_rows) {
        case 2: accumulate_q4(act, w, NULL, pair, blocks, 1, acc); continue;
        case 4: accumulate_q4(act, w, NULL, pair, blocks, 2, acc); continue;
        case 6: accumulate_q4(act, w, NULL, pair, blocks, 3, acc); continue;
        case 8: accumulate_q4(act, w, NULL, pair, blocks, 4, acc); continue;
        default: break;
        }
        q4_panel panel;
        pack_q4_i8mm(panel, w);
        if (wide_rows) {
          for (; row + 8 <= paired; row += 8)
            accumulate_q4(act + (size_t)row*blocks, w, panel, pair + row*step,
                          blocks, 4, acc + row);
        }
        if (twelve_rows) {
          for (; row + 6 <= paired; row += 6)
            accumulate_q4(act + (size_t)row*blocks, w, panel, pair + row*step,
                          blocks, 3, acc + row);
        }
        if (four_rows) {
          for (; row + 4 <= paired; row += 4)
            accumulate_q4(act + (size_t)row*blocks, w, panel, pair + row*step,
                          blocks, 2, acc + row);
        }
        for (; row + 2 <= paired; row += 2)
          accumulate_q4(act + (size_t)row*blocks, w, panel, pair + row*step,
                        blocks, 1, acc + row);
      }
    }
    for (int row = 0; row < paired; ++row)
      vst1q_f32(dst + (size_t)row*stride + 4*tile, acc[row]);
  }
  if (rows&1)
    q8k_matvec(q6,weights,x+(size_t)(rows-1)*blocks,dst+(size_t)(rows-1)*stride,tiles,blocks);
}
#endif
