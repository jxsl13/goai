//go:build q8k && cgo && (darwin || linux)

#include "x86_helpers.h"
#include <stddef.h>
#include <string.h>

#define Q8K_VNNI                                                               \
  __attribute__((target("avx2,fma,f16c,avx512bw,avx512vl,avx512vnni")))

Q8K_VNNI static inline __m128i minima(const q8k_activation *x,
                                      const q4_tile *w) {
  __m128i sums = _mm_loadu_si128((const __m128i *)x->sums);
  __m128i lo =
      _mm_shuffle_epi8(sums, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1,
                                           -1, -1, -1, -1, -1, -1));
  __m128i hi = _mm_srai_epi16(_mm_add_epi16(sums, _mm_set1_epi16(128)), 8);
  hi = _mm_packs_epi16(hi, hi);
  __m128i m0 = _mm_loadu_si128((const __m128i *)w->minimum.dot[0]);
  __m128i m1 = _mm_loadu_si128((const __m128i *)w->minimum.dot[1]);
  __m128i a =
      _mm_dpbusd_epi32(_mm_setzero_si128(), m0, _mm_shuffle_epi32(lo, 0));
  __m128i b =
      _mm_dpbusd_epi32(_mm_setzero_si128(), m0, _mm_shuffle_epi32(hi, 0));
  a = _mm_dpbusd_epi32(a, m1, _mm_shuffle_epi32(lo, 0x55));
  b = _mm_dpbusd_epi32(b, m1, _mm_shuffle_epi32(hi, 0x55));
  return _mm_add_epi32(a, _mm_slli_epi32(b, 8));
}

Q8K_VNNI static inline void q4_dots(const uint8_t *w, const int8_t *x,
                                    __m128i *low, __m128i *high) {
  __m128i q = _mm_loadu_si128((const __m128i *)w);
  __m128i mask = _mm_set1_epi8(15);
  *low = _mm_dpbusd_epi32(*low, _mm_and_si128(q, mask), repeat_four(x));
  *high = _mm_dpbusd_epi32(*high, _mm_and_si128(_mm_srli_epi16(q, 4), mask),
                           repeat_four(x + 32));
}
Q8K_VNNI static inline __m128 q4_dot(const q8k_activation *x,
                                     const q4_tile *w) {
  __m128i sum = _mm_setzero_si128();
  for (int h = 0; h < 4; ++h) {
    __m128i lo0 = _mm_setzero_si128(), lo1 = lo0, hi0 = lo0, hi1 = lo0;
    for (int g = 0; g < 8; g += 2) {
      const int8_t *v = x->qs + 64 * h + 4 * g;
      q4_dots(w->q[h][g], v, &lo0, &hi0);
      q4_dots(w->q[h][g + 1], v + 4, &lo1, &hi1);
    }
    sum = _mm_add_epi32(
        sum, _mm_mullo_epi32(_mm_add_epi32(lo0, lo1),
                             _mm_cvtepu8_epi32(load_four(w->scale[2 * h]))));
    sum = _mm_add_epi32(
        sum,
        _mm_mullo_epi32(_mm_add_epi32(hi0, hi1),
                        _mm_cvtepu8_epi32(load_four(w->scale[2 * h + 1]))));
  }
  __m128 scaled = _mm_mul_ps(half_scales(w->d), _mm_cvtepi32_ps(sum));
  return _mm_mul_ps(
      _mm_set1_ps(x->scale),
      _mm_fnmadd_ps(half_scales(w->dm), _mm_cvtepi32_ps(minima(x, w)), scaled));
}

Q8K_VNNI static inline __m128i signed_dot(__m128i acc, __m128i w,
                                          const int8_t *x) {
  return _mm_dpbusd_epi32(acc, _mm_abs_epi8(w),
                          _mm_sign_epi8(repeat_four(x), w));
}
Q8K_VNNI static inline __m128 q6_dot(const q8k_activation *x,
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
    const int8_t *v = x->qs + 16 * h;
    __m128i ac = signed_dot(_mm_setzero_si128(), _mm_and_si128(a, high), v);
    __m128i bd = signed_dot(_mm_setzero_si128(), _mm_and_si128(b, high), v + 4);
    ac = signed_dot(ac, _mm_and_si128(c, high), v + 8);
    bd = signed_dot(bd, tail, v + 12);
    sum = _mm_add_epi32(
        sum, _mm_mullo_epi32(_mm_add_epi32(ac, bd),
                             _mm_cvtepi8_epi32(load_four(w->scale[h]))));
  }
  return _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(x->scale), half_scales(w->d)),
                    _mm_cvtepi32_ps(_mm_srai_epi32(sum, 2)));
}

Q8K_VNNI void q8k_matvec_vnni(int q6, const uint8_t *weights,
                              const q8k_activation *x, float *out, int tiles,
                              int blocks) {
  for (int i = 0; i < tiles; ++i) {
    __m128 sum = _mm_setzero_ps();
    if (q6) {
      const q6_tile *w = (const q6_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = _mm_add_ps(sum, q6_dot(x + j, w + j));
    } else {
      const q4_tile *w = (const q4_tile *)weights + (size_t)i * blocks;
      for (int j = 0; j < blocks; ++j)
        sum = _mm_add_ps(sum, q4_dot(x + j, w + j));
    }
    _mm_storeu_ps(out + 4 * i, sum);
  }
}
