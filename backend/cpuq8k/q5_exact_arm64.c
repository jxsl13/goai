//go:build cgo && (darwin || linux)

#include "kernels.h"
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

// The raw GGUF path retains separate multiply and subtract operations.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

// Q5 codes fit in five positive bits. Put them in the high byte of
// each lane and convert from fixed point without widening through u16.
static inline float32x4_t q5_expand_codes(uint8x16_t codes, uint8x16_t lanes) {
  return vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(codes, lanes)), 24);
}

#define Q5_LANES(i) ((uint8x16_t){255,255,255,(i), 255,255,255,(i)+1, \
                                   255,255,255,(i)+2, 255,255,255,(i)+3})
// A biased code represents the exact float32 value 32 + code. Its
// exponent byte is 0x42 and the next byte is the packed five-bit code
// shifted left twice. TBL supplies both bytes and clears the others.
#define Q5_BIASED_LANES(i) ((uint8x16_t){255,255,(i),16, 255,255,(i)+1,16, \
                                          255,255,(i)+2,16, 255,255,(i)+3,16})
static inline __attribute__((always_inline)) float32x4_t q5_expand_biased(
    uint8x16_t codes, uint8x16_t lanes) {
  const uint8x16x2_t table = {{codes, vdupq_n_u8(0x42)}};
  return vreinterpretq_f32_u8(vqtbl2q_u8(table, lanes));
}
#define Q5_CODE(q,i,rebased) ((rebased) ? q5_expand_biased((q), Q5_BIASED_LANES(i)) \
                                        : q5_expand_codes((q), Q5_LANES(i)))
#define Q5_EXPANSION(q,rebased) {Q5_CODE(q,0,rebased), Q5_CODE(q,4,rebased), \
                                  Q5_CODE(q,8,rebased), Q5_CODE(q,12,rebased)}

typedef enum {
  q5_subtract_offset,
  q5_add_bias,
  q5_fuse_bias,
  q5_rebased_bias,
} q5_affine_mode;

static inline void q5_mac(float32x4_t sum[4], float32x4_t paired[4], uint8x16_t q,
                          const float *x, const float *y, float gain, float offset,
                          int pair, q5_affine_mode mode) {
  const float32x4_t data[] = Q5_EXPANSION(q, mode == q5_rebased_bias);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    float32x4_t affine = vdupq_n_f32(offset);
    float32x4_t w;
    if (mode >= q5_fuse_bias) {
      // The product of a finite half scale, 6-bit group scale and
      // 5-bit code fits exactly in float32. Only the affine sum rounds.
      w = vfmaq_n_f32(affine, data[i], gain);
    } else {
      float32x4_t product = vmulq_n_f32(data[i], gain);
      w = mode == q5_add_bias ? vaddq_f32(product, affine)
                              : vsubq_f32(product, affine);
    }
    sum[i] = vfmaq_f32(sum[i], vld1q_f32(x + 4*i), w);
    if (pair)
      paired[i] = vfmaq_f32(paired[i], vld1q_f32(y + 4*i), w);
  }
}

static inline void q5_scale(const uint8_t *s, int band, float d, float dm,
                            float *gain, float *offset) {
  if (band < 4) {
    *gain = d * (s[band] & 63);
    *offset = dm * (s[band + 4] & 63);
  } else {
    *gain = d * ((s[band + 4] & 15) | ((s[band - 4] >> 6) << 4));
    *offset = dm * ((s[band + 4] >> 4) | ((s[band] >> 6) << 4));
  }
}

static inline uint8x16_t q5_with_high_bit(uint8x16_t nibble, uint8x16_t high) {
  return vorrq_u8(nibble, vshlq_n_u8(vandq_u8(high, vdupq_n_u8(1)), 4));
}

// Match the single-row GGUF kernel: reduce four float32 vector
// accumulators per superblock, then combine the block sums in float64.
static inline __attribute__((always_inline)) void q5_exact_row(const float *x, const float *other,
    const uint8_t *weights, float *out, float *paired_out, int blocks, int pair) {
  const uint8x16_t low_mask = vdupq_n_u8(15);
  double total = 0.0, paired_total = 0.0;
  for (int block = 0; block < blocks; ++block, weights += 176) {
    uint32_t packed;
    memcpy(&packed, weights, sizeof(packed));
    const float32x4_t scales = vcvt_f32_f16(vreinterpret_f16_u32(vcreate_u32(packed)));
    const float d = vgetq_lane_f32(scales, 0), dm = vgetq_lane_f32(scales, 1);
    uint8x16_t high0 = vld1q_u8(weights + 16), high1 = vld1q_u8(weights + 32);
    float32x4_t a[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    float32x4_t b[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
#pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
      const uint8x16_t q0 = vld1q_u8(weights + 48 + 32*p);
      const uint8x16_t q1 = vld1q_u8(weights + 64 + 32*p);
      const size_t start = (size_t)block * 256 + 64*p;
      const float *in = x + start, *y = pair ? other + start : NULL;
      float gain, offset;
      q5_scale(weights + 4, 2*p, d, dm, &gain, &offset);
      q5_mac(a, b, q5_with_high_bit(vandq_u8(low_mask, q0), high0),
             in, y, gain, offset, pair, q5_subtract_offset);
      q5_mac(a, b, q5_with_high_bit(vandq_u8(low_mask, q1), high1),
             in + 16, pair ? y + 16 : NULL, gain, offset, pair, q5_subtract_offset);
      q5_scale(weights + 4, 2*p+1, d, dm, &gain, &offset);
      high0 = vshrq_n_u8(high0, 1);
      high1 = vshrq_n_u8(high1, 1);
      q5_mac(a, b, q5_with_high_bit(vshrq_n_u8(q0, 4), high0),
             in + 32, pair ? y + 32 : NULL, gain, offset, pair, q5_subtract_offset);
      q5_mac(a, b, q5_with_high_bit(vshrq_n_u8(q1, 4), high1),
             in + 48, pair ? y + 48 : NULL, gain, offset, pair, q5_subtract_offset);
      high0 = vshrq_n_u8(high0, 1);
      high1 = vshrq_n_u8(high1, 1);
    }
    total += vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
    if (pair)
      paired_total += vaddvq_f32(vaddq_f32(vaddq_f32(b[0], b[1]), vaddq_f32(b[2], b[3])));
  }
  *out = (float)total;
  if (pair)
    *paired_out = (float)paired_total;
}

void q5_exact_matvec(const float *x, const uint8_t *weights, float *out,
                     int rows, int blocks) {
  for (int row = 0; row < rows; ++row, weights += (size_t)blocks * 176)
    q5_exact_row(x, NULL, weights, out + row, NULL, blocks, 0);
}

void q5_exact_matmat(const float *x, const uint8_t *weights, float *out,
                     int rows, int cols, int blocks, int stride) {
  const size_t k = (size_t)blocks * 256;
  for (int col = 0; col < cols; ++col, weights += (size_t)blocks * 176) {
    int row = 0;
    for (; row + 1 < rows; row += 2)
      q5_exact_row(x + row*k, x + (row+1)*k, weights,
                   out + (size_t)row*stride + col,
                   out + (size_t)(row+1)*stride + col, blocks, 1);
    if (row < rows)
      q5_exact_row(x + row*k, NULL, weights, out + (size_t)row*stride + col, NULL, blocks, 0);
  }
}

// Retain the wire header so callers can reconstruct the exact GGUF bytes
// for inputs outside the native row paths.
typedef struct {
  uint8_t header[16];
  float affine[16];
  uint8_t codes[256];
} q5_exact_block;

_Static_assert(sizeof(q5_exact_block) == 336, "unexpected Q5_K packed block stride");

// Both half-derived terms are multiples of 2^-24 and the difference
// has magnitude below 2^28. Binary64 represents it exactly.
static inline double q5_rebase(float gain, float bias) {
  return (double)bias - 32.0 * (double)gain;
}

// Return 0 for raw projection, 1 for the ordinary packed layout and 2
// for packed codes with the exponent supplied by a table lookup.
int q5_exact_pack(const uint8_t *raw, uint8_t *packed, size_t blocks, int allow_rebase) {
  q5_exact_block *out = (q5_exact_block *)packed;
  int finite = 1, rebase = allow_rebase;
  for (size_t block = 0; block < blocks; ++block, raw += 176) {
    q5_exact_block *b = out + block;
    memcpy(b->header, raw, sizeof b->header);
    uint32_t scales;
    memcpy(&scales, raw, sizeof scales);
    // Keep nonfinite scales on the ordinary path, which preserves the
    // separate dequantization operations and their NaN behavior.
    finite &= (scales & 0x7c00u) != 0x7c00u &&
              (scales & 0x7c000000u) != 0x7c000000u;
    float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u32(vcreate_u32(scales)));
    for (int band = 0; band < 8; ++band) {
      q5_scale(raw + 4, band, vgetq_lane_f32(d, 0), vgetq_lane_f32(d, 1),
               &b->affine[2*band], &b->affine[2*band+1]);
      // Keep the additive term ready for the decode FMA.
      b->affine[2*band+1] = -b->affine[2*band+1];
      if (rebase && finite) {
        const float gain = b->affine[2*band], bias = b->affine[2*band+1];
        const double shifted = q5_rebase(gain, bias);
        // Keep the original route when rebasing would round, or
        // change a negative zero produced by a zero code.
        if (gain == 0.0f || shifted == 0.0 ||
            (bias == 0.0f && signbit(bias) && gain < 0.0f) ||
            shifted != (double)(float)shifted)
          rebase = 0;
      }
      for (int i = 0; i < 32; ++i) {
        uint8_t low = (raw[48+band/2*32+i] >> (4*(band%2))) & 15;
        uint8_t high = (raw[16+i] >> band) & 1;
        b->codes[band*32+i] = low | (high << 4);
      }
    }
  }
  if (!finite) return 0;
  if (!rebase) return 1;
  for (size_t block = 0; block < blocks; ++block) {
    q5_exact_block *b = out + block;
    for (int band = 0; band < 8; ++band)
      b->affine[2*band+1] = (float)q5_rebase(b->affine[2*band], b->affine[2*band+1]);
    for (int i = 0; i < 256; ++i)
      b->codes[i] <<= 2;
  }
  return 2;
}

void q5_exact_unpack(const uint8_t *packed, uint8_t *raw, size_t blocks, int rebased) {
  const q5_exact_block *src = (const q5_exact_block *)packed;
  const int shift = rebased ? 2 : 0;
  for (size_t block = 0; block < blocks; ++block, raw += 176) {
    const q5_exact_block *b = src + block;
    memcpy(raw, b->header, sizeof b->header);
    for (int i = 0; i < 32; ++i) {
      uint8_t high = 0;
      for (int pair = 0; pair < 4; ++pair) {
        uint8_t lowCode = b->codes[64*pair+i] >> shift;
        uint8_t highCode = b->codes[64*pair+32+i] >> shift;
        raw[48+32*pair+i] = (lowCode & 15) | ((highCode & 15) << 4);
        high |= ((lowCode >> 4) & 1) << (2*pair);
        high |= ((highCode >> 4) & 1) << (2*pair+1);
      }
      raw[16+i] = high;
    }
  }
}

static inline __attribute__((always_inline)) void q5_packed_row(const float *x, const float *other,
    const q5_exact_block *w, float *out, float *paired_out, int blocks, int pair, q5_affine_mode mode) {
  double total = 0.0, paired_total = 0.0;
  for (int block = 0; block < blocks; ++block) {
    const q5_exact_block *b = w + block;
    float32x4_t a[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    float32x4_t p[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
#pragma clang loop unroll(full)
    for (int band = 0; band < 8; ++band) {
      const size_t start = (size_t)block*256 + 32*band;
      const uint8_t *codes = b->codes + 32*band;
      const float *left = x + start, *right = pair ? other + start : NULL;
      float gain = b->affine[2*band], bias = b->affine[2*band+1];
      q5_mac(a, p, vld1q_u8(codes), left, right, gain, bias, pair, mode);
      q5_mac(a, p, vld1q_u8(codes+16), left+16, pair ? right+16 : NULL, gain, bias, pair, mode);
    }
    total += vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
    if (pair)
      paired_total += vaddvq_f32(vaddq_f32(vaddq_f32(p[0], p[1]), vaddq_f32(p[2], p[3])));
  }
  *out = (float)total;
  if (pair)
    *paired_out = (float)paired_total;
}

static inline __attribute__((always_inline)) void q5_packed_matvec_layout(
    const float *x, const uint8_t *packed, float *out, int rows, int blocks, q5_affine_mode mode) {
  const q5_exact_block *w = (const q5_exact_block *)packed;
  for (int row = 0; row < rows; ++row, w += blocks)
    q5_packed_row(x, NULL, w, out+row, NULL, blocks, 0, mode);
}

void q5_packed_matvec(const float *x, const uint8_t *packed, float *out, int rows, int blocks, int rebased) {
  if (rebased)
    q5_packed_matvec_layout(x, packed, out, rows, blocks, q5_rebased_bias);
  else
    q5_packed_matvec_layout(x, packed, out, rows, blocks, q5_fuse_bias);
}

static inline __attribute__((always_inline)) void q5_mac4(
    float32x4_t sum[16], uint8x16_t q, const float *x, float gain, float bias, int rebased) {
  const float32x4_t data[] = Q5_EXPANSION(q, rebased);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const float32x4_t w = rebased ? vfmaq_n_f32(vdupq_n_f32(bias), data[i], gain)
                                 : vaddq_f32(vmulq_n_f32(data[i], gain), vdupq_n_f32(bias));
    sum[4*i]   = vfmaq_laneq_f32(sum[4*i],   vld1q_f32(x + 16*i),      w, 0);
    sum[4*i+1] = vfmaq_laneq_f32(sum[4*i+1], vld1q_f32(x + 16*i + 4),  w, 1);
    sum[4*i+2] = vfmaq_laneq_f32(sum[4*i+2], vld1q_f32(x + 16*i + 8),  w, 2);
    sum[4*i+3] = vfmaq_laneq_f32(sum[4*i+3], vld1q_f32(x + 16*i + 12), w, 3);
  }
}

typedef struct {
  float32x4_t partial[4];
} q5_partial;

// Pair two output columns without doubling the tile's register footprint.
// Process eight of the original sixteen feature streams per pass, reusing
// the four activation vectors for both columns before advancing.
static inline __attribute__((always_inline)) void q5_paired_halves(
    const float *input, const q5_exact_block *first, const q5_exact_block *second,
    q5_partial *result0, q5_partial *result1, int feature, int rebased) {
  float32x4_t a[8] = {{0}}, b[8] = {{0}};
  for (int band = 0; band < 8; ++band) {
    const float g0 = first->affine[2*band], bias0 = first->affine[2*band+1];
    const float g1 = second->affine[2*band], bias1 = second->affine[2*band+1];
#pragma clang loop unroll(full)
    for (int half = 0; half < 2; ++half) {
      const int offset = 32*band + 16*half + feature;
      const uint8x16_t q0 = vcombine_u8(vld1_u8(first->codes + offset), vdup_n_u8(0));
      const uint8x16_t q1 = vcombine_u8(vld1_u8(second->codes + offset), vdup_n_u8(0));
      const float *x = input+4*offset;
#pragma clang loop unroll(full)
      for (int i = 0; i < 2; ++i) {
        const float32x4_t qv0 = Q5_CODE(q0, i*4, rebased);
        const float32x4_t qv1 = Q5_CODE(q1, i*4, rebased);
        const float32x4_t w0 = rebased ? vfmaq_n_f32(vdupq_n_f32(bias0), qv0, g0)
                                        : vaddq_f32(vmulq_n_f32(qv0, g0), vdupq_n_f32(bias0));
        const float32x4_t w1 = rebased ? vfmaq_n_f32(vdupq_n_f32(bias1), qv1, g1)
                                        : vaddq_f32(vmulq_n_f32(qv1, g1), vdupq_n_f32(bias1));
        const float32x4_t x0 = vld1q_f32(x+16*i);
        const float32x4_t x1 = vld1q_f32(x+16*i+4);
        const float32x4_t x2 = vld1q_f32(x+16*i+8);
        const float32x4_t x3 = vld1q_f32(x+16*i+12);
        a[4*i]   = vfmaq_laneq_f32(a[4*i],   x0, w0, 0);
        a[4*i+1] = vfmaq_laneq_f32(a[4*i+1], x1, w0, 1);
        a[4*i+2] = vfmaq_laneq_f32(a[4*i+2], x2, w0, 2);
        a[4*i+3] = vfmaq_laneq_f32(a[4*i+3], x3, w0, 3);
        b[4*i]   = vfmaq_laneq_f32(b[4*i],   x0, w1, 0);
        b[4*i+1] = vfmaq_laneq_f32(b[4*i+1], x1, w1, 1);
        b[4*i+2] = vfmaq_laneq_f32(b[4*i+2], x2, w1, 2);
        b[4*i+3] = vfmaq_laneq_f32(b[4*i+3], x3, w1, 3);
      }
    }
  }
#pragma clang loop unroll(full)
  for (int i=0;i<4;i++) {
    result0->partial[i] = vaddq_f32(a[i], a[i+4]);
    result1->partial[i] = vaddq_f32(b[i], b[i+4]);
  }
}

static inline float32x4_t q5_pair_reduce(q5_partial l, q5_partial r) {
  float32x4_t lanes[4];
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) lanes[i] = vaddq_f32(l.partial[i], r.partial[i]);
  return vaddq_f32(vaddq_f32(lanes[0], lanes[1]), vaddq_f32(lanes[2], lanes[3]));
}

static inline void q5_store4(float *out, int stride, float64x2_t left, float64x2_t right) {
  const float32x4_t lanes = vcvt_high_f32_f64(vcvt_f32_f64(left), right);
  out[0] = vgetq_lane_f32(lanes, 0);
  out[(size_t)stride] = vgetq_lane_f32(lanes, 1);
  out[(size_t)2*stride] = vgetq_lane_f32(lanes, 2);
  out[(size_t)3*stride] = vgetq_lane_f32(lanes, 3);
}

static inline __attribute__((always_inline)) void q5_paired_four(const float *x, const q5_exact_block *first,
    const q5_exact_block *second, float *out, int blocks, int stride, int rebased) {
  float64x2_t left0 = vdupq_n_f64(0), right0 = vdupq_n_f64(0);
  float64x2_t left1 = vdupq_n_f64(0), right1 = vdupq_n_f64(0);
  for (int block = 0; block < blocks; ++block) {
    q5_partial l0, l1, r0, r1;
    const float *input = x + (size_t)block * 1024;
    q5_paired_halves(input, first+block, second+block, &l0, &l1, 0, rebased);
    q5_paired_halves(input, first+block, second+block, &r0, &r1, 8, rebased);
    const float32x4_t one = q5_pair_reduce(l0, r0), two = q5_pair_reduce(l1, r1);
    left0 = vaddq_f64(left0, vcvt_f64_f32(vget_low_f32(one)));
    right0 = vaddq_f64(right0, vcvt_high_f64_f32(one));
    left1 = vaddq_f64(left1, vcvt_f64_f32(vget_low_f32(two)));
    right1 = vaddq_f64(right1, vcvt_high_f64_f32(two));
  }
  q5_store4(out, stride, left0, right0);
  q5_store4(out+1, stride, left1, right1);
}

// Keep the same 16 accumulation streams and reduction tree for each
// input row, with the four independent rows in SIMD lanes.
static inline __attribute__((always_inline)) void q5_packed_four(
    const float *x, const q5_exact_block *weights, float *out,
    int blocks, int stride, int rebased) {
  float64x2_t left = vdupq_n_f64(0), right = vdupq_n_f64(0);
  for (int block = 0; block < blocks; ++block) {
    const q5_exact_block *b = weights + block;
    float32x4_t a[16] = {{0}};
    #pragma clang loop unroll_count(2)
    for (int band = 0; band < 8; ++band) {
      const float *input = x + (size_t)block*1024 + 128*band;
      const uint8_t *codes = b->codes + 32*band;
      const float gain = b->affine[2*band], bias = b->affine[2*band+1];
      q5_mac4(a, vld1q_u8(codes), input, gain, bias, rebased);
      q5_mac4(a, vld1q_u8(codes+16), input+64, gain, bias, rebased);
    }
    float32x4_t lanes[4];
#pragma clang loop unroll(full)
    for (int lane = 0; lane < 4; ++lane)
      lanes[lane] = vaddq_f32(vaddq_f32(a[lane], a[4+lane]),
                            vaddq_f32(a[8+lane], a[12+lane]));
    float32x4_t combined = vaddq_f32(vaddq_f32(lanes[0], lanes[1]),
                                     vaddq_f32(lanes[2], lanes[3]));
    left = vaddq_f64(left, vcvt_f64_f32(vget_low_f32(combined)));
    right = vaddq_f64(right, vcvt_high_f64_f32(combined));
  }
  float32x4_t values = vcvt_high_f32_f64(vcvt_f32_f64(left), right);
  out[0] = vgetq_lane_f32(values, 0);
  out[(size_t)stride] = vgetq_lane_f32(values, 1);
  out[(size_t)2*stride] = vgetq_lane_f32(values, 2);
  out[(size_t)3*stride] = vgetq_lane_f32(values, 3);
}

// Pack four activation rows together so each SIMD lane holds a different
// row. The same packed activations are shared across output-column workers.
void q5_interleave_inputs(const float *x, float *interleaved, int rows, int width) {
  const size_t k = (size_t)width;
  for (int row = 0; row < rows; row += 4) {
    const float *src = x+row*k;
    float *dst = interleaved+row*k;
    for (size_t i = 0; i < k; i += 4) {
      float32x4x4_t v = {{vld1q_f32(src+i), vld1q_f32(src+k+i),
                          vld1q_f32(src+2*k+i), vld1q_f32(src+3*k+i)}};
      vst4q_f32(dst+4*i, v);
    }
  }
}

static void q5_packed_remainder(const float *x, const q5_exact_block *w,
    float *out, int row, int rows, int blocks, int stride, int rebased) {
  const q5_affine_mode mode = rebased ? q5_rebased_bias : q5_add_bias;
  const size_t k = (size_t)blocks * 256;
  for (; row+1 < rows; row += 2)
    q5_packed_row(x+row*k, x+(row+1)*k, w,
                 out+(size_t)row*stride, out+(size_t)(row+1)*stride, blocks, 1, mode);
  if (row < rows)
    q5_packed_row(x+row*k, NULL, w, out+(size_t)row*stride, NULL, blocks, 0, mode);
}

static inline __attribute__((always_inline)) void q5_packed_matmat_layout(const float *x, const float *interleaved,
    const uint8_t *packed, float *out, int rows, int cols, int blocks, int stride, int paired, int rebased) {
  const size_t k = (size_t)blocks * 256;
  const int full = rows & ~3;
  const q5_exact_block *w = (const q5_exact_block *)packed;
  int col = 0;
  if (paired) {
    for (; col+1 < cols; col += 2, w += 2*(size_t)blocks) {
      for (int row = 0; row < full; row += 4)
        q5_paired_four(interleaved+row*k, w, w+blocks, out+(size_t)row*stride+col, blocks, stride, rebased);
      q5_packed_remainder(x, w, out+col, full, rows, blocks, stride, rebased);
      q5_packed_remainder(x, w+blocks, out+col+1, full, rows, blocks, stride, rebased);
    }
  }
  for (; col < cols; ++col, w += blocks) {
    for (int row = 0; row < full; row += 4)
      q5_packed_four(interleaved+row*k, w, out+(size_t)row*stride+col, blocks, stride, rebased);
    q5_packed_remainder(x, w, out+col, full, rows, blocks, stride, rebased);
  }
}

void q5_packed_matmat(const float *x, const float *interleaved,
    const uint8_t *packed, float *out, int rows, int cols, int blocks, int stride, int paired, int rebased) {
  if (rebased)
    q5_packed_matmat_layout(x, interleaved, packed, out, rows, cols, blocks, stride, paired, 1);
  else
    q5_packed_matmat_layout(x, interleaved, packed, out, rows, cols, blocks, stride, paired, 0);
}

typedef struct {
  const float *x;
  const uint8_t *weights;
  float *out;
  int blocks, rebased;
} exact_q5_job;

static void q5_packed_rows(uintptr_t handle, int lo, int hi) {
  const exact_q5_job *job = (const exact_q5_job *)handle;
  q5_packed_matvec(job->x, job->weights + (size_t)lo*job->blocks*sizeof(q5_exact_block),
                   job->out + lo, hi - lo, job->blocks, job->rebased);
}

int q5_packed_team(q8k_team *team, const float *x, const uint8_t *weights, float *out, int rows, int blocks, int width, int rebased) {
  exact_q5_job job = { x, weights, out, blocks, rebased };
  // Rows are independent. Let faster cores claim more of a large projection.
  return q8k_team_run_rows(team, q5_packed_rows, (uintptr_t)&job, rows, width, 64);
}
