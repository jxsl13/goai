#ifndef GOAI_CPUQ8K_KERNELS_H
#define GOAI_CPUQ8K_KERNELS_H
#include <stdint.h>

#if defined(__x86_64__)
#define Q8K_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define Q8K_TARGET
#endif
typedef struct {
  float scale;
  int8_t qs[256];
  int16_t sums[8];
} q8k_activation;
// Four consecutive outputs form the four lanes of a dot-product accumulator.
// Each vector holds four weight bytes from each output row.
typedef struct {
  uint16_t d[4], dm[4];
  uint8_t scale[8][4], min[8][4];
  uint8_t q[4][8][16];
} q4_tile;
typedef struct {
  uint16_t d[4];
  int8_t scale[16][4];
  int8_t q[16][4][16];
} q6_tile;
int q8k_available(void);
int q8k_tile_bytes(int six);
void q8k_pack(int six, const uint8_t *raw, uint8_t *dst, int n, int blocks);
void q8k_unpack(int q6, const uint8_t *packed, uint8_t *raw, int n, int blocks);
void q8k_matvec(int six, const uint8_t *weights, const q8k_activation *x,
                float *dst, int tiles, int blocks);
#endif
