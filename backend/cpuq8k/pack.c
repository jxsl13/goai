//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

#include "kernels.h"
#include <string.h>
// Input position i selects one of four 4-byte vectors in this subgroup.
// Its lane belongs to output row r. GGUF encodes the quant with a bias of
// 32; toggling its high bit gives its signed six-bit representation.
static inline void put_q6(q6_tile *tile, int subgroup, int r, int i,
                          unsigned code) {
  unsigned vector = (unsigned)i / 4, lane = 4 * (unsigned)r + ((unsigned)i & 3);
  unsigned bits = code ^ 32;
  if (vector < 3) {
    tile->q[subgroup][vector][lane] = (uint8_t)(bits << 2);
  } else {
    for (unsigned part = 0; part < 3; ++part)
      tile->q[subgroup][part][lane] |= (bits >> (2 * part)) & 3;
  }
}

static inline unsigned get_q6(const q6_tile *tile, int subgroup, int r, int i) {
  unsigned vector = (unsigned)i / 4, lane = 4 * (unsigned)r + ((unsigned)i & 3);
  unsigned bits;
  if (vector < 3) {
    bits = tile->q[subgroup][vector][lane] >> 2;
  } else {
    bits = (tile->q[subgroup][0][lane] & 3) |
           ((tile->q[subgroup][1][lane] & 3) << 2) |
           ((tile->q[subgroup][2][lane] & 3) << 4);
  }
  return bits ^ 32;
}

void q8k_pack(int q6, const uint8_t *raw, uint8_t *dst, int n, int blocks) {
  for (int tile = 0; tile < n / 4; ++tile)
    for (int b = 0; b < blocks; ++b) {
      for (int r = 0; r < 4; ++r) {
        const uint8_t *w =
            raw + ((size_t)(4 * tile + r) * blocks + b) * (q6 ? 210 : 144);
        if (!q6) {
          q4_tile *v = ((q4_tile *)dst) + (size_t)tile * blocks + b;
          memcpy(v->d + r, w, 2);
          memcpy(v->dm + r, w + 2, 2);
          const uint8_t *s = w + 4;
          for (int j = 0; j < 8; ++j) {
            v->scale[j][r] =
                j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
            v->min[j / 4][r][j % 4] =
                j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
          }
          for (int j = 0; j < 4; ++j)
            for (int g = 0; g < 8; ++g)
              memcpy(v->q[j][g] + 4 * r, w + 16 + 32 * j + 4 * g, 4);
        } else {
          q6_tile *v = ((q6_tile *)dst) + (size_t)tile * blocks + b;
          memcpy(v->d + r, w + 208, 2);
          for (int j = 0; j < 16; ++j) {
            v->scale[j][r] = (int8_t)w[192 + j];
            for (int i = 0; i < 16; ++i) {
              int idx = 16 * j + i, h = idx / 128, sub = (idx / 32) % 4,
                  pos = idx % 32;
              int lo = w[64 * h + (sub & 1) * 32 + pos];
              lo = sub >= 2 ? lo >> 4 : lo & 15;
              int hi = (w[128 + h * 32 + pos] >> (2 * sub)) & 3;
              put_q6(v, j, r, i, lo | (hi << 4));
            }
          }
        }
      }
    }
}
int q8k_tile_bytes(int q6) { return q6 ? sizeof(q6_tile) : sizeof(q4_tile); }

// Reverse the four-row interleave for callers that need the ordinary kernel.
// Retaining the half-precision scale bits also preserves NaN payloads.
void q8k_unpack(int q6, const uint8_t *packed, uint8_t *raw, int n,
                int blocks) {
  for (int tile = 0; tile < n / 4; ++tile) {
    for (int b = 0; b < blocks; ++b) {
      size_t index = (size_t)tile * blocks + b;
      for (int r = 0; r < 4; ++r) {
        uint8_t *w =
            raw + ((size_t)(4 * tile + r) * blocks + b) * (q6 ? 210 : 144);
        if (!q6) {
          const q4_tile *v = (const q4_tile *)packed + index;
          memcpy(w, v->d + r, 2);
          memcpy(w + 2, v->dm + r, 2);
          for (int j = 0; j < 4; ++j) {
            w[4 + j] = v->scale[j][r] | ((v->scale[j + 4][r] >> 4) << 6);
            w[8 + j] = v->min[j / 4][r][j % 4] | ((v->min[1][r][j] >> 4) << 6);
            w[12 + j] = (v->scale[j + 4][r] & 15) | (v->min[1][r][j] << 4);
            for (int g = 0; g < 8; ++g)
              memcpy(w + 16 + 32 * j + 4 * g, v->q[j][g] + 4 * r, 4);
          }
        } else {
          const q6_tile *v = (const q6_tile *)packed + index;
          memset(w, 0, 192);
          for (int j = 0; j < 16; ++j) {
            w[192 + j] = (uint8_t)v->scale[j][r];
            for (int i = 0; i < 16; ++i) {
              int idx = 16 * j + i, h = idx / 128, sub = (idx / 32) % 4,
                  pos = idx % 32;
              int value = get_q6(v, j, r, i);
              w[64 * h + (sub & 1) * 32 + pos] |= (value & 15)
                                                  << (sub >= 2 ? 4 : 0);
              w[128 + 32 * h + pos] |= (value >> 4) << (2 * sub);
            }
          }
          memcpy(w + 208, v->d + r, 2);
        }
      }
    }
  }
}
