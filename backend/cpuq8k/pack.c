//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

#include "kernels.h"
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
Q8K_TARGET static inline float load_half(const uint8_t *p) {
  uint16_t value;
  memcpy(&value, p, sizeof(value));
  return _cvtsh_ss(value);
}
#else
Q8K_TARGET static inline float load_half(const uint8_t *p) {
  __fp16 value;
  memcpy(&value, p, sizeof(value));
  return (float)value;
}
#endif
Q8K_TARGET void q8k_pack(int q6, const uint8_t *raw, uint8_t *dst, int n, int blocks) {
  for (int tile = 0; tile < n / 4; ++tile)
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < 4; ++r) {
        const uint8_t *w =
            raw + ((size_t)(4 * tile + r) * blocks + b) * (q6 ? 210 : 144);
        if (!q6) {
          q4_tile *v = ((q4_tile *)dst) + (size_t)tile * blocks + b;
          v->d[r] = load_half(w);
          v->dm[r] = load_half(w + 2);
          const uint8_t *s = w + 4;
          for (int j = 0; j < 8; ++j) {
            v->scale[j][r] =
                j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
            v->min[j][r] =
                j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
          }
          for (int j = 0; j < 4; ++j)
            for (int g = 0; g < 8; ++g)
              memcpy(v->q[j][g] + 4 * r, w + 16 + 32 * j + 4 * g, 4);
        } else {
          q6_tile *v = ((q6_tile *)dst) + (size_t)tile * blocks + b;
          v->d[r] = load_half(w + 208);
          for (int j = 0; j < 16; ++j) {
            v->scale[j][r] = (int8_t)w[192 + j];
            for (int i = 0; i < 16; ++i) {
              int idx = 16 * j + i, h = idx / 128, sub = (idx / 32) % 4,
                  pos = idx % 32;
              int lo = w[64 * h + (sub & 1) * 32 + pos];
              lo = sub >= 2 ? lo >> 4 : lo & 15;
              int hi = (w[128 + h * 32 + pos] >> (2 * sub)) & 3;
              v->q[j][i / 4][r * 4 + (i & 3)] = lo + (hi << 4) - 32;
            }
          }
        }
      }
    }
}
int q8k_tile_bytes(int q6) { return q6 ? sizeof(q6_tile) : sizeof(q4_tile); }
