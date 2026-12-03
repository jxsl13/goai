//go:build q8k && cgo && (darwin || linux)

#include "kernels.h"
#include <immintrin.h>
#include <stddef.h>
#include <string.h>

int q8k_available(void) {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("f16c");
}

Q8K_TARGET static inline __m128 half_scales(const uint16_t *p) {
  return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p));
}
Q8K_TARGET static inline __m128i load_four(const void *p) {
  int32_t value;
  memcpy(&value, p, sizeof(value));
  return _mm_cvtsi32_si128(value);
}

Q8K_TARGET static inline __m128i repeat_four(const int8_t *p) {
  return _mm_broadcastd_epi32(load_four(p));
}

// Each lane sums four products. The largest possible adjacent sum is below
// the signed-16 saturation limit for both 4-bit and 6-bit weights.
Q8K_TARGET static inline __m128i dot_four(__m128i weight, __m128i activation) {
  return _mm_madd_epi16(_mm_maddubs_epi16(weight, activation),
                        _mm_set1_epi16(1));
}

Q8K_TARGET static inline __m128i q4_minimum_sum(const q8k_activation *x,
                                                const q4_tile *w) {
  __m128i sums = _mm_loadu_si128((const __m128i *)x->sums);
  __m128i lo =
      _mm_shuffle_epi8(sums, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1,
                                           -1, -1, -1, -1, -1, -1));
  __m128i hi = _mm_srai_epi16(_mm_add_epi16(sums, _mm_set1_epi16(128)), 8);
  hi = _mm_packs_epi16(hi, hi);
  __m128i m0 = _mm_loadu_si128((const __m128i *)w->min[0]);
  __m128i m1 = _mm_loadu_si128((const __m128i *)w->min[1]);
  __m128i low = _mm_add_epi32(dot_four(m0, _mm_shuffle_epi32(lo, 0)),
                              dot_four(m1, _mm_shuffle_epi32(lo, 0x55)));
  __m128i high = _mm_add_epi32(dot_four(m0, _mm_shuffle_epi32(hi, 0)),
                               dot_four(m1, _mm_shuffle_epi32(hi, 0x55)));
  return _mm_add_epi32(low, _mm_slli_epi32(high, 8));
}

Q8K_TARGET static inline __m128 dot_q4_tile(const q8k_activation *x,
                                            const q4_tile *w) {
  __m128i sum = _mm_setzero_si128();
  const __m128i mask = _mm_set1_epi8(15);
  for (int h = 0; h < 4; ++h) {
    __m128i low = _mm_setzero_si128(), high = _mm_setzero_si128();
    for (int g = 0; g < 8; ++g) {
      __m128i packed = _mm_loadu_si128((const __m128i *)w->q[h][g]);
      __m128i a = _mm_and_si128(packed, mask);
      __m128i b = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
      low =
          _mm_add_epi32(low, dot_four(a, repeat_four(x->qs + 64 * h + 4 * g)));
      high = _mm_add_epi32(
          high, dot_four(b, repeat_four(x->qs + 64 * h + 32 + 4 * g)));
    }
    sum = _mm_add_epi32(
        sum,
        _mm_mullo_epi32(low, _mm_cvtepu8_epi32(load_four(w->scale[2 * h]))));
    sum = _mm_add_epi32(sum, _mm_mullo_epi32(high, _mm_cvtepu8_epi32(load_four(
                                                       w->scale[2 * h + 1]))));
  }
  __m128 scaled = _mm_mul_ps(half_scales(w->d), _mm_cvtepi32_ps(sum));
  return _mm_mul_ps(_mm_set1_ps(x->scale),
                    _mm_fnmadd_ps(half_scales(w->dm),
                                  _mm_cvtepi32_ps(q4_minimum_sum(x, w)),
                                  scaled));
}

Q8K_TARGET static inline __m128i signed_dot_four(__m128i weight,
                                                 __m128i activation) {
  return dot_four(_mm_abs_epi8(weight), _mm_sign_epi8(activation, weight));
}

Q8K_TARGET static inline __m128 dot_q6_tile(const q8k_activation *x,
                                            const q6_tile *w) {
  __m128i sum = _mm_setzero_si128();
  const __m128i high = _mm_set1_epi8(-4), low = _mm_set1_epi8(3);
  for (int h = 0; h < 16; ++h) {
    __m128i a = _mm_loadu_si128((const __m128i *)w->q[h][0]);
    __m128i b = _mm_loadu_si128((const __m128i *)w->q[h][1]);
    __m128i c = _mm_loadu_si128((const __m128i *)w->q[h][2]);
    __m128i tail =
        _mm_or_si128(_mm_slli_epi16(_mm_and_si128(a, low), 2),
                     _mm_or_si128(_mm_slli_epi16(_mm_and_si128(b, low), 4),
                                  _mm_slli_epi16(_mm_and_si128(c, low), 6)));
    const int8_t *row = x->qs + 16 * h;
    // The four signed weights carry a factor of four. Even the largest
    // adjacent product sum fits int16 (2 * 128 * 127).
    __m128i ab = _mm_add_epi32(
        signed_dot_four(_mm_and_si128(a, high), repeat_four(row)),
        signed_dot_four(_mm_and_si128(b, high), repeat_four(row + 4)));
    __m128i cd = _mm_add_epi32(
        signed_dot_four(_mm_and_si128(c, high), repeat_four(row + 8)),
        signed_dot_four(tail, repeat_four(row + 12)));
    sum = _mm_add_epi32(
        sum, _mm_mullo_epi32(_mm_add_epi32(ab, cd),
                             _mm_cvtepi8_epi32(load_four(w->scale[h]))));
  }
  // The scaled 256-term sum fits int32. Remove the exact integer factor
  // before conversion to retain the original floating-point operations.
  return _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(x->scale), half_scales(w->d)),
                    _mm_cvtepi32_ps(_mm_srai_epi32(sum, 2)));
}

Q8K_TARGET void q8k_matvec(int q6, const uint8_t *weights,
                           const q8k_activation *x, float *dst, int tiles,
                           int blocks) {
  for (int i = 0; i < tiles; ++i) {
    __m128 sum = _mm_setzero_ps();
    if (q6) {
      const q6_tile *w = (const q6_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = _mm_add_ps(sum, dot_q6_tile(x + j, w + j));
    } else {
      const q4_tile *w = (const q4_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = _mm_add_ps(sum, dot_q4_tile(x + j, w + j));
    }
    _mm_storeu_ps(dst + 4 * i, sum);
  }
}

Q8K_TARGET static inline float maximum8(__m256 x) {
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
}
Q8K_TARGET static inline __m128i quantize16(const float *x, __m256 multiplier) {
  __m256 a = _mm256_mul_ps(_mm256_loadu_ps(x), multiplier);
  __m256 b = _mm256_mul_ps(_mm256_loadu_ps(x + 8), multiplier);
  a = _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  b = _mm256_round_ps(b, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256i words =
      _mm256_packs_epi32(_mm256_cvttps_epi32(a), _mm256_cvttps_epi32(b));
  // PACK works independently inside each 128-bit lane. Restore input order.
  words = _mm256_permute4x64_epi64(words, _MM_SHUFFLE(3, 1, 2, 0));
  return _mm_packs_epi16(_mm256_castsi256_si128(words),
                         _mm256_extracti128_si256(words, 1));
}

Q8K_TARGET int q8k_quantize(const float *x, q8k_activation *dst, int blocks) {
  for (int b = 0; b < blocks; ++b, x += 256) {
    __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps(),
           invalid = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 8) {
      __m256 v = _mm256_loadu_ps(x + i);
      invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
      lo = _mm256_min_ps(lo, v);
      hi = _mm256_max_ps(hi, v);
    }
    if (_mm256_movemask_ps(invalid))
      return 0;
    float multiplier;
    if (!q8k_multiplier(x, -maximum8(_mm256_sub_ps(_mm256_setzero_ps(), lo)),
                        maximum8(hi), &multiplier))
      return 0;
    if (multiplier == 0) {
      memset(dst + b, 0, sizeof(*dst));
      continue;
    }
    dst[b].scale = 1.0f / multiplier;
    __m256 scale = _mm256_set1_ps(multiplier);
    for (int group = 0; group < 8; ++group) {
      int first = 32 * group;
      __m128i a = quantize16(x + first, scale),
              c = quantize16(x + first + 16, scale);
      _mm_storeu_si128((__m128i *)(dst[b].qs + first), a);
      _mm_storeu_si128((__m128i *)(dst[b].qs + first + 16), c);
      __m128i pairs = _mm_add_epi16(_mm_maddubs_epi16(_mm_set1_epi8(1), a),
                                    _mm_maddubs_epi16(_mm_set1_epi8(1), c));
      __m128i sums = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
      sums = _mm_hadd_epi32(sums, sums);
      dst[b].sums[group] =
          (int16_t)_mm_cvtsi128_si32(_mm_hadd_epi32(sums, sums));
    }
  }
  return 1;
}
