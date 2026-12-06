//go:build q8k && q8kamx && cgo

#include "kernels.h"
#include <asm/prctl.h>
#include <cpuid.h>
#include <immintrin.h>
#include <stddef.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AMX_TARGET                                                             \
  __attribute__((target(                                                       \
      "amx-int8,amx-tile,avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))

int q8k_prepare_int8_amx(void) {
  unsigned eax, ebx, ecx, edx;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
    return 0;
  if ((edx & ((1u << 24) | (1u << 25))) != ((1u << 24) | (1u << 25)))
    return 0;
  // Linux saves AMX tile data only after the process has requested it.
  enum { XFEATURE_XTILEDATA = 18 };
  return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

typedef struct {
  uint8_t palette, start_row, reserved0[14];
  uint16_t columns[8];
  uint8_t reserved1[16], rows[8], reserved2[8];
} amx_tile_config;

_Static_assert(sizeof(amx_tile_config) == 64, "invalid AMX palette size");

typedef struct {
  uint8_t low[64][64], high[64][64];
  uint8_t minima[2][64];
  uint16_t d[16], dm[16];
} q8k_amx_weights;

AMX_TARGET static inline __m512i join_tiles(const uint8_t *a, const uint8_t *b,
                                            const uint8_t *c,
                                            const uint8_t *d) {
  __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)a));
  v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)b), 1);
  v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)c), 2);
  return _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i *)d), 3);
}

AMX_TARGET static inline __m512i repeat_scales(const uint8_t *scales) {
  return _mm512_mullo_epi32(
      _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)scales)),
      _mm512_set1_epi32(0x01010101));
}

// Split exact scaled weights into two byte planes. A dot with the unsigned
// low plane plus 256 times a dot with the high plane recovers the full sum.
AMX_TARGET static inline void store_scaled(q8k_amx_weights *out, int row,
                                           __m512i q, __m512i scales,
                                           int signed_weights) {
  __m256i q0 = _mm512_castsi512_si256(q);
  __m256i q1 = _mm512_extracti64x4_epi64(q, 1);
  __m256i s0 = _mm512_castsi512_si256(scales);
  __m256i s1 = _mm512_extracti64x4_epi64(scales, 1);
  __m512i p0, p1;
  if (signed_weights) {
    p0 = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(q0), _mm512_cvtepi8_epi16(s0));
    p1 = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(q1), _mm512_cvtepi8_epi16(s1));
  } else {
    p0 = _mm512_mullo_epi16(_mm512_cvtepu8_epi16(q0), _mm512_cvtepu8_epi16(s0));
    p1 = _mm512_mullo_epi16(_mm512_cvtepu8_epi16(q1), _mm512_cvtepu8_epi16(s1));
  }
  _mm256_storeu_si256((__m256i *)out->low[row], _mm512_cvtepi16_epi8(p0));
  _mm256_storeu_si256((__m256i *)(out->low[row] + 32),
                      _mm512_cvtepi16_epi8(p1));
  _mm256_storeu_si256((__m256i *)out->high[row],
                      _mm512_cvtepi16_epi8(_mm512_srli_epi16(p0, 8)));
  _mm256_storeu_si256((__m256i *)(out->high[row] + 32),
                      _mm512_cvtepi16_epi8(_mm512_srli_epi16(p1, 8)));
}

AMX_TARGET static void pack_q4_amx(q8k_amx_weights *out, const q4_tile *w,
                                   int blocks) {
  const __m512i mask = _mm512_set1_epi8(15);
  const q4_tile *b[4] = {w, w + blocks, w + 2 * blocks, w + 3 * blocks};
  for (int tile = 0; tile < 4; ++tile) {
    memcpy(out->d + 4 * tile, b[tile]->d, 8);
    memcpy(out->dm + 4 * tile, b[tile]->dm, 8);
    memcpy(out->minima[0] + 16 * tile, b[tile]->minimum.dot[0], 16);
    memcpy(out->minima[1] + 16 * tile, b[tile]->minimum.dot[1], 16);
  }
  for (int h = 0; h < 4; ++h) {
    uint8_t step0[16], step1[16];
    for (int tile = 0; tile < 4; ++tile) {
      memcpy(step0 + 4 * tile, b[tile]->scale[2 * h], 4);
      memcpy(step1 + 4 * tile, b[tile]->scale[2 * h + 1], 4);
    }
    __m512i s0 = repeat_scales(step0), s1 = repeat_scales(step1);
    for (int g = 0; g < 8; ++g) {
      __m512i v = join_tiles(b[0]->q[h][g], b[1]->q[h][g], b[2]->q[h][g],
                             b[3]->q[h][g]);
      store_scaled(out, 16 * h + g, _mm512_and_si512(v, mask), s0, 0);
      store_scaled(out, 16 * h + 8 + g,
                   _mm512_and_si512(_mm512_srli_epi16(v, 4), mask), s1, 0);
    }
  }
}

AMX_TARGET static inline __m512i signed_q6(__m512i bytes) {
  __m512i u =
      _mm512_and_si512(_mm512_srli_epi16(bytes, 2), _mm512_set1_epi8(63));
  __m512i bias = _mm512_set1_epi8(32);
  return _mm512_sub_epi8(_mm512_xor_si512(u, bias), bias);
}

AMX_TARGET static void pack_q6_amx(q8k_amx_weights *out, const q6_tile *w,
                                   int blocks) {
  const q6_tile *b[4] = {w, w + blocks, w + 2 * blocks, w + 3 * blocks};
  const __m512i low = _mm512_set1_epi8(3);
  for (int tile = 0; tile < 4; ++tile)
    memcpy(out->d + 4 * tile, b[tile]->d, 8);
  for (int g = 0; g < 16; ++g) {
    uint8_t step[16];
    for (int tile = 0; tile < 4; ++tile)
      memcpy(step + 4 * tile, b[tile]->scale[g], 4);
    __m512i scales = repeat_scales(step);
    __m512i a =
        join_tiles(b[0]->q[g][0], b[1]->q[g][0], b[2]->q[g][0], b[3]->q[g][0]);
    __m512i v =
        join_tiles(b[0]->q[g][1], b[1]->q[g][1], b[2]->q[g][1], b[3]->q[g][1]);
    __m512i c =
        join_tiles(b[0]->q[g][2], b[1]->q[g][2], b[2]->q[g][2], b[3]->q[g][2]);
    __m512i tail = _mm512_or_si512(
        _mm512_slli_epi16(_mm512_and_si512(a, low), 2),
        _mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(v, low), 4),
                        _mm512_slli_epi16(_mm512_and_si512(c, low), 6)));
    store_scaled(out, 4 * g + 0, signed_q6(a), scales, 1);
    store_scaled(out, 4 * g + 1, signed_q6(v), scales, 1);
    store_scaled(out, 4 * g + 2, signed_q6(c), scales, 1);
    store_scaled(out, 4 * g + 3, signed_q6(tail), scales, 1);
  }
}

AMX_TARGET static inline __m512i block_minima(const q8k_activation *x,
                                              __m512i w0, __m512i w1) {
  const __m128i indices =
      _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
  __m128i sums = _mm_loadu_si128((const __m128i *)x->sums);
  __m128i lo = _mm_shuffle_epi8(sums, indices);
  __m128i hi = _mm_packs_epi16(_mm_srai_epi16(sums, 8), _mm_setzero_si128());
  __m512i a = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                  _mm512_set1_epi32(_mm_cvtsi128_si32(lo)), w0);
  a = _mm512_dpbusd_epi32(a, _mm512_set1_epi32(_mm_extract_epi32(lo, 1)), w1);
  __m512i b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0,
                                  _mm512_set1_epi32(_mm_cvtsi128_si32(hi)));
  b = _mm512_dpbusd_epi32(b, w1, _mm512_set1_epi32(_mm_extract_epi32(hi, 1)));
  return _mm512_add_epi32(a, _mm512_slli_epi32(b, 8));
}

AMX_TARGET void q8k_matmat_amx(int q6, const uint8_t *weights,
                               const q8k_activation *x, float *dst, int tiles,
                               int blocks, int rows, int stride) {
  amx_tile_config config = {
      .palette = 1, .columns = {64, 64, 64, 64}, .rows = {16, 16, 16, 16}};
  _tile_loadconfig(&config);
  size_t pitch = 4 * (size_t)q8k_tile_bytes(q6) * blocks;
  for (int tile = 0; tile < tiles; ++tile) {
    for (int b = 0; b < blocks; ++b) {
      q8k_amx_weights w;
      const uint8_t *packed =
          weights + (size_t)tile * pitch + (size_t)b * q8k_tile_bytes(q6);
      if (q6)
        pack_q6_amx(&w, (const q6_tile *)packed, blocks);
      else
        pack_q4_amx(&w, (const q4_tile *)packed, blocks);
      __m512 d = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w.d));
      __m512 dm =
          q6 ? _mm512_setzero_ps()
             : _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w.dm));
      __m512i min0 =
          q6 ? _mm512_setzero_si512() : _mm512_loadu_si512(w.minima[0]);
      __m512i min1 =
          q6 ? _mm512_setzero_si512() : _mm512_loadu_si512(w.minima[1]);
      for (int row = 0; row < rows; row += 16) {
        const q8k_activation *a = x + (size_t)row * blocks + b;
        __attribute__((aligned(64))) int32_t lo[16][16], hi[16][16];
        _tile_zero(0);
        _tile_zero(1);
        for (int group = 0; group < 4; ++group) {
          _tile_loadd(2, a->qs + 64 * group, sizeof(*a) * blocks);
          _tile_loadd(3, w.low + 16 * group, 64);
          _tile_dpbsud(0, 2, 3);
          _tile_loadd(3, w.high + 16 * group, 64);
          if (q6)
            _tile_dpbssd(1, 2, 3);
          else
            _tile_dpbsud(1, 2, 3);
        }
        _tile_stored(0, lo, 64);
        _tile_stored(1, hi, 64);
        for (int r = 0; r < 16 && row + r < rows; ++r) {
          float *y = dst + (size_t)(row + r) * stride + 16 * tile;
          const q8k_activation *row_x = a + r * blocks;
          __m512 scale = _mm512_set1_ps(row_x->scale);
          __m512 sum = _mm512_cvtepi32_ps(
              _mm512_add_epi32(_mm512_load_si512(lo[r]),
                               _mm512_slli_epi32(_mm512_load_si512(hi[r]), 8)));
          __m512 value;
          if (q6)
            value = _mm512_mul_ps(_mm512_mul_ps(d, scale), sum);
          else {
            __m512 scaled = _mm512_mul_ps(d, sum);
            value = _mm512_mul_ps(
                scale,
                _mm512_fnmadd_ps(
                    dm, _mm512_cvtepi32_ps(block_minima(row_x, min0, min1)),
                    scaled));
          }
          _mm512_storeu_ps(y, _mm512_add_ps(_mm512_loadu_ps(y), value));
        }
      }
    }
  }
  _tile_release();
}
