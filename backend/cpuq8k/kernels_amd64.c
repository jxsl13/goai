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
        offset, _mm_mullo_epi32(_mm_set1_epi32(x->sums[2 * h]),
                                _mm_cvtepu8_epi32(load_four(w->min[2 * h]))));
    offset = _mm_add_epi32(
        offset,
        _mm_mullo_epi32(_mm_set1_epi32(x->sums[2 * h + 1]),
                        _mm_cvtepu8_epi32(load_four(w->min[2 * h + 1]))));
  }
  __m128 scaled = _mm_mul_ps(half_scales(w->d), _mm_cvtepi32_ps(sum));
  return _mm_mul_ps(
      _mm_set1_ps(x->scale),
      _mm_fnmadd_ps(half_scales(w->dm), _mm_cvtepi32_ps(offset), scaled));
}

Q8K_TARGET static inline __m128 dot_q6_tile(const q8k_activation *x,
                                            const q6_tile *w) {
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
