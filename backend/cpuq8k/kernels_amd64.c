//go:build q8k && cgo && (darwin || linux)

#include "x86_helpers.h"
#include <stddef.h>
#include <string.h>

static int use_vnni;
int q8k_compact_weights(void) { return use_vnni; }
int q8k_available(void) {
  __builtin_cpu_init();
#ifndef Q8K_TEST_AVX2_ONLY
  use_vnni = __builtin_cpu_supports("avx512vnni") &&
             __builtin_cpu_supports("avx512vl") &&
             __builtin_cpu_supports("avx512bw");
#endif
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("f16c");
}

// Each lane sums four products. The largest possible adjacent sum is below
// the signed-16 saturation limit for both 4-bit and 6-bit weights.
Q8K_TARGET static inline __m128i dot_four(__m128i weight, __m128i activation) {
  return _mm_madd_epi16(_mm_maddubs_epi16(weight, activation),
                        _mm_set1_epi16(1));
}

Q8K_TARGET static inline __m128 dot_q4_tile(const q8k_activation *x,
                                            const q4_tile *w) {
  __m128i sum = _mm_setzero_si128(), offset = _mm_setzero_si128();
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
    offset = _mm_add_epi32(
        offset, _mm_mullo_epi32(
                    _mm_set1_epi32(x->sums[2 * h]),
                    _mm_cvtepu8_epi32(load_four(w->minimum.groups[2 * h]))));
    offset = _mm_add_epi32(
        offset, _mm_mullo_epi32(_mm_set1_epi32(x->sums[2 * h + 1]),
                                _mm_cvtepu8_epi32(
                                    load_four(w->minimum.groups[2 * h + 1]))));
  }
  __m128 scaled = _mm_mul_ps(half_scales(w->d), _mm_cvtepi32_ps(sum));
  return _mm_mul_ps(
      _mm_set1_ps(x->scale),
      _mm_fnmadd_ps(half_scales(w->dm), _mm_cvtepi32_ps(offset), scaled));
}

Q8K_TARGET static inline __m128 dot_q6_tile(const q8k_activation *x,
                                            const q6_wide_tile *w) {
  __m128i sum = _mm_setzero_si128();
  for (int h = 0; h < 16; ++h) {
    __m128i dot = _mm_setzero_si128();
    for (int g = 0; g < 4; ++g) {
      __m128i q = _mm_loadu_si128((const __m128i *)w->q[h][g]);
      __m128i a = repeat_four(x->qs + 16 * h + 4 * g);
      // The unsigned multiply consumes |q|. Transfer q's sign to the
      // activation, whose range [-127,127] makes negation representable.
      dot = _mm_add_epi32(dot, dot_four(_mm_abs_epi8(q), _mm_sign_epi8(a, q)));
    }
    sum = _mm_add_epi32(
        sum, _mm_mullo_epi32(dot, _mm_cvtepi8_epi32(load_four(w->scale[h]))));
  }
  return _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(x->scale), half_scales(w->d)),
                    _mm_cvtepi32_ps(sum));
}

void q8k_matvec_vnni(int q6, const uint8_t *w, const q8k_activation *x,
                     float *out, int tiles, int blocks);
Q8K_TARGET void q8k_matvec(int q6, const uint8_t *weights,
                           const q8k_activation *x, float *dst, int tiles,
                           int blocks) {
  if (use_vnni) {
    q8k_matvec_vnni(q6, weights, x, dst, tiles, blocks);
    return;
  }
  for (int i = 0; i < tiles; ++i) {
    __m128 sum = _mm_setzero_ps();
    if (q6) {
      const q6_wide_tile *w =
          (const q6_wide_tile *)weights + (size_t)i * blocks;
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
