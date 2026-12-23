#ifndef GOAI_CPUQ8K_KERNELS_H
#define GOAI_CPUQ8K_KERNELS_H
#include <math.h>
#include <stdint.h>

#if defined(__x86_64__)
#define Q8K_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define Q8K_TARGET
#endif
typedef struct {
  float scale;
  int8_t qs[256];
#if defined(__aarch64__)
  // Eight signed low bytes followed by eight rounded signed high bytes.
  int8_t sums[16];
#else
  int16_t sums[8];
#endif
} q8k_activation;
// Four consecutive outputs form the four lanes of a dot-product accumulator.
// Each vector holds four weight bytes from each output row.
typedef struct {
  uint16_t d[4], dm[4];
  uint8_t scale[8][4];
  union {
    int8_t dot[2][4][4];  // four subgroup minima for each output lane
    uint8_t groups[8][4]; // AVX2 fallback, grouped with the scales
  } minimum;
  uint8_t q[4][8][16];
} q4_tile;
// Each subgroup contains four logical vectors of sixteen signed six-bit
// weights. Three vectors occupy the high six bits of these bytes. The
// fourth is distributed across their low two bits.
#if defined(__aarch64__)
typedef struct {
  // Four signed scale rows share one load beside their weight vectors.
  uint8_t q[4][3][16];
  int8_t scale[16];
} q6_subgroups;
typedef struct {
  q6_subgroups groups[4];
  uint16_t d[4];
} q6_tile;
#define Q6_CODES(tile, h) ((tile)->groups[(h) / 4].q[(h) % 4])
#define Q6_SCALES(tile, h) ((tile)->groups[(h) / 4].scale + 4 * ((h) % 4))
#else
typedef struct {
  uint8_t q[16][3][16];
  int8_t scale[16][4];
  uint16_t d[4];
} q6_tile;
#define Q6_CODES(tile, h) ((tile)->q[h])
#define Q6_SCALES(tile, h) ((tile)->scale[h])
#endif
_Static_assert(sizeof(q6_tile) == 840, "compact Q6_K tile size");
typedef struct {
  uint16_t d[4];
  int8_t scale[16][4];
  int8_t q[16][4][16];
} q6_wide_tile;
#if defined(__x86_64__)
int q8k_compact_weights(void);
#else
static inline int q8k_compact_weights(void) { return 1; }
#endif

// Use GGML's first signed peak when both signs reach the same magnitude.
// A zero multiplier denotes an all-zero block.
static inline int q8k_multiplier(const float *x, float low, float high,
                                 float *multiplier) {
  if (!isfinite(low) || !isfinite(high))
    return 0;
  if (low == 0 && high == 0) {
    *multiplier = 0;
    return 1;
  }
  float peak = high;
  if (high < -low)
    peak = low;
  else if (high == -low) {
    for (int i = 0; i < 256; ++i) {
      if (fabsf(x[i]) == high) {
        peak = x[i];
        break;
      }
    }
  }
  *multiplier = -127.0f / peak;
  return isfinite(*multiplier) && *multiplier != 0;
}
int q8k_quantize(const float *x, q8k_activation *dst, int blocks);
int q8k_available(void);
int q8k_tile_bytes(int six);
void q8k_pack(int six, const uint8_t *raw, uint8_t *dst, int n, int blocks);
void q8k_unpack(int q6, const uint8_t *packed, uint8_t *raw, int n, int blocks);
void q8k_matvec(int six, const uint8_t *weights, const q8k_activation *x,
                float *dst, int tiles, int blocks);
typedef struct q8k_team q8k_team;
typedef void (*q8k_row_runner)(uintptr_t, int, int);
// A zero grain guarantees one callback per participant. A positive grain
// permits dynamic ranges of that many rows on an idle M2 Pro team.
int q8k_team_run_rows(q8k_team *team, q8k_row_runner run, uintptr_t handle,
                      int rows, int limit, int grain);
#ifdef GOAI_Q8K_FFN
int goai_swiglu_f64(float *gate, const float *up, int n);
int q8k_team_run_ffn(q8k_team *team, const q8k_activation *x,
                    q8k_activation *hidden, int blocks, int hidden_blocks,
                    int limit, int q0, const uint8_t *w0, float *d0, int n0,
                    int q1, const uint8_t *w1, float *d1, int n1, int q2,
                    const uint8_t *w2, float *d2, int n2);
#ifdef GOAI_Q8K_I8MM
int q8k_team_run_ffn_batch(q8k_team *team, const q8k_activation *x,
                           const int8_t *packed, q8k_activation *hidden,
                           int8_t *hidden_packed, int blocks, int hidden_blocks,
                           int rows, int limit, int q0, const uint8_t *w0, int n0,
                           int q1, const uint8_t *w1, int n1, int q2,
                           const uint8_t *w2, float *d2, int n2);
#endif
#endif
int q8k_core_limit(void);
int q8k_group_limit(uint32_t *cache_bytes);
q8k_team *q8k_team_new(int width, int group_limit);
void q8k_team_free(q8k_team *team);
void q8k_team_park_idle(q8k_team *team);
void q8k_team_run(q8k_team *team, int q6, const uint8_t *weights,
                  const q8k_activation *x, float *dst, int tiles, int blocks,
                  int limit);
void q8k_team_run_group(q8k_team *t, const q8k_activation *x, int blocks,
                        int limit, int q0, const uint8_t *w0, float *d0, int n0,
                        int q1, const uint8_t *w1, float *d1, int n1, int q2,
                        const uint8_t *w2, float *d2, int n2);
#endif
