#ifndef GOAI_CPUQ8K_X86_HELPERS_H
#define GOAI_CPUQ8K_X86_HELPERS_H
#include "kernels.h"
#include <immintrin.h>
#include <string.h>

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

#endif
