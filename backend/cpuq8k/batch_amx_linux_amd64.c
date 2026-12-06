//go:build q8k && cgo

#include "kernels.h"
#include <cpuid.h>
#include <immintrin.h>
#include <stddef.h>
#include <sys/syscall.h>
#include <unistd.h>

#define AMX_TARGET __attribute__((target("amx-int8,amx-tile,avx512f,avx512bw,avx512vl,fma,f16c")))

int q8k_prepare_int8_amx(void) {
  unsigned eax, ebx, ecx, edx;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
    return 0;
  if ((edx & ((1u << 24) | (1u << 25))) != ((1u << 24) | (1u << 25)))
    return 0;
  return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
}

typedef struct {
  uint8_t palette, start_row, reserved0[14];
  uint16_t columns[8];
  uint8_t reserved1[16], rows[8], reserved2[8];
} amx_tile_config;

typedef struct {
  int8_t data[16][8][64];
  int32_t scales[16][16];
  int32_t minima[8][16];
  uint16_t d[16], dm[16];
} q8k_amx_weights;

AMX_TARGET static void pack_q4_amx(q8k_amx_weights *out, const q4_tile *w, int blocks) {
  const __m128i mask = _mm_set1_epi8(15);
  for (int tile = 0; tile < 4; ++tile) {
    const q4_tile *b = w + (size_t)tile * blocks;
    for (int h = 0; h < 4; ++h) {
      for (int g = 0; g < 8; ++g) {
        __m128i v = _mm_loadu_si128((const __m128i *)b->q[h][g]);
        _mm_storeu_si128((__m128i *)(out->data[2*h][g] + 16*tile),
                         _mm_and_si128(v,mask));
        _mm_storeu_si128((__m128i *)(out->data[2*h+1][g] + 16*tile),
                         _mm_and_si128(_mm_srli_epi16(v,4),mask));
      }
    }
    for (int r = 0; r < 4; ++r) {
      int c = 4*tile+r;
      out->d[c]=b->d[r];
      out->dm[c]=b->dm[r];
      for (int group=0;group<8;++group) {
        out->scales[group][c]=b->scale[group][r];
        out->minima[group][c]=b->minimum.dot[group/4][r][group%4];
      }
    }
  }
}

AMX_TARGET static inline __m128i signed_q6(__m128i bytes) {
  __m128i u=_mm_and_si128(_mm_srli_epi16(bytes,2),_mm_set1_epi8(63));
  __m128i bias=_mm_set1_epi8(32);
  return _mm_sub_epi8(_mm_xor_si128(u,bias),bias);
}

AMX_TARGET static void pack_q6_amx(q8k_amx_weights *out, const q6_tile *w, int blocks) {
  const __m128i low = _mm_set1_epi8(3);
  for (int tile=0;tile<4;++tile) {
    const q6_tile *b=w+(size_t)tile*blocks;
    for (int group=0;group<16;++group) {
      __m128i a=_mm_loadu_si128((const __m128i *)b->q[group][0]);
      __m128i v=_mm_loadu_si128((const __m128i *)b->q[group][1]);
      __m128i c=_mm_loadu_si128((const __m128i *)b->q[group][2]);
      __m128i tail=_mm_or_si128(_mm_slli_epi16(_mm_and_si128(a,low),2),
          _mm_or_si128(_mm_slli_epi16(_mm_and_si128(v,low),4),
                       _mm_slli_epi16(_mm_and_si128(c,low),6)));
      _mm_storeu_si128((__m128i *)(out->data[group][0]+16*tile),signed_q6(a));
      _mm_storeu_si128((__m128i *)(out->data[group][1]+16*tile),signed_q6(v));
      _mm_storeu_si128((__m128i *)(out->data[group][2]+16*tile),signed_q6(c));
      _mm_storeu_si128((__m128i *)(out->data[group][3]+16*tile),signed_q6(tail));
    }
    for(int r=0;r<4;++r) {
      out->d[4*tile+r]=b->d[r];
      for(int group=0;group<16;++group)
        out->scales[group][4*tile+r]=b->scale[group][r];
    }
  }
}

AMX_TARGET void q8k_matmat_amx(int q6, const uint8_t *weights, const q8k_activation *x,
                   float *dst, int tiles, int blocks, int rows, int stride) {
  int groups=q6?16:8, group_size=q6?16:32;
  amx_tile_config config={.palette=1,
      .columns={64,group_size,64},.rows={16,16,group_size/4}};
  _tile_loadconfig(&config);
  size_t pitch=4*(size_t)q8k_tile_bytes(q6)*blocks;
  for (int tile=0;tile<tiles;++tile) {
    for (int b=0;b<blocks;++b) {
      q8k_amx_weights w;
      const uint8_t *packed=weights+(size_t)tile*pitch+(size_t)b*q8k_tile_bytes(q6);
      if (q6)
        pack_q6_amx(&w,(const q6_tile *)packed,blocks);
      else
        pack_q4_amx(&w,(const q4_tile *)packed,blocks);
      __m512 d=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w.d));
      __m512 dm=q6?_mm512_setzero_ps():_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w.dm));
      for (int row=0;row<rows;row+=16) {
        const q8k_activation *a=x+(size_t)row*blocks+b;
        __m512i sum[16], mins[16];
        for (int r=0;r<16;++r)
          sum[r]=mins[r]=_mm512_setzero_si512();
        for (int group=0;group<groups;++group) {
          __attribute__((aligned(64))) int32_t dot[16][16];
          _tile_zero(0);
          _tile_loadd(1,a->qs+group*group_size,sizeof(*a)*blocks);
          _tile_loadd(2,w.data[group],64);
          if(q6) _tile_dpbssd(0,1,2);
          else _tile_dpbsud(0,1,2);
          _tile_stored(0,dot,64);
          __m512i scales=_mm512_loadu_si512(w.scales[group]);
          __m512i minima=q6?_mm512_setzero_si512():_mm512_loadu_si512(w.minima[group]);
          for(int r=0;r<16;++r) {
            sum[r]=_mm512_add_epi32(sum[r],_mm512_mullo_epi32(_mm512_load_si512(dot[r]),scales));
            if(!q6)
              mins[r]=_mm512_add_epi32(mins[r],_mm512_mullo_epi32(_mm512_set1_epi32(a[r*blocks].sums[group]),minima));
          }
        }
        for(int r=0;r<16;++r) {
          float *y=dst+(size_t)(row+r)*stride+16*tile;
          __m512 scale=_mm512_set1_ps(a[r*blocks].scale);
          __m512 value;
          if(q6)
            value=_mm512_mul_ps(_mm512_mul_ps(d,scale),_mm512_cvtepi32_ps(sum[r]));
          else {
            __m512 scaled=_mm512_mul_ps(d,_mm512_cvtepi32_ps(sum[r]));
            value=_mm512_mul_ps(scale,_mm512_fnmadd_ps(dm,_mm512_cvtepi32_ps(mins[r]),scaled));
          }
          _mm512_storeu_ps(y,_mm512_add_ps(_mm512_loadu_ps(y),value));
        }
      }
    }
  }
  _tile_release();
}
