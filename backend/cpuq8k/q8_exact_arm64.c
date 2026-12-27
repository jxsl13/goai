//go:build cgo && (darwin || linux)

#include "kernels.h"
#include <arm_neon.h>
#include <string.h>

typedef struct {
  const float *x;
  const uint8_t *weights;
  float *out;
  int rows, stride, k;
} q8_job;

// Widen the four signed bytes into the high bytes of int32 lanes.
static inline float32x4_t q8_values(uint8x16_t codes, int start) {
  const uint8x16_t lanes = {255,255,255,start, 255,255,255,start+1,
                            255,255,255,start+2, 255,255,255,start+3};
  return vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(codes, lanes)), 24);
}

// Keep the four independent FMA chains and pairwise reduction of
// gguf.dotQ8RowNeon. Only the dequantization is shared between inputs.
static inline __attribute__((always_inline)) void q8_project_rows(
    const q8_job *job, const uint8_t *w, int col, int first, int count) {
  float32x4_t acc[4][4] = {0};
  for (int i = 0; i < job->k; i += 32, w += 34) {
    uint16_t bits;
    memcpy(&bits, w, sizeof(bits));
    float scale = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0);
#pragma clang loop unroll(full)
    for (int half = 0; half < 2; ++half) {
      uint8x16_t codes = vld1q_u8(w + 2 + half*16);
#pragma clang loop unroll(full)
      for (int lane = 0; lane < 4; ++lane) {
        float32x4_t weight = vmulq_n_f32(q8_values(codes, lane*4), scale);
        for (int r = 0; r < count; ++r) {
          const float *x = job->x + (size_t)(first+r)*job->k + i + half*16 + lane*4;
          acc[r][lane] = vfmaq_f32(acc[r][lane], vld1q_f32(x), weight);
        }
      }
    }
  }
  for (int r = 0; r < count; ++r) {
    float32x4_t *a = acc[r];
    job->out[(size_t)(first+r)*job->stride + col] =
        vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
  }
}

static void q8_columns(uintptr_t handle, int lo, int hi) {
  const q8_job *job = (const q8_job *)handle;
  for (int col = lo; col < hi; ++col) {
    const uint8_t *w = job->weights + (size_t)col*(job->k/32)*34;
    int row = 0;
    for (; row+4 <= job->rows; row += 4)
      q8_project_rows(job, w, col, row, 4);
    for (; row < job->rows; ++row)
      q8_project_rows(job, w, col, row, 1);
  }
}

void q8_exact_project(q8k_team *team, const float *x, const uint8_t *weights,
                      float *out, int rows, int cols, int k, int width, int stride) {
  q8_job job = {x, weights, out, rows, stride, k};
  if (team)
    q8k_team_run_rows(team, q8_columns, (uintptr_t)&job, cols, width, 0);
  else
    q8_columns((uintptr_t)&job, 0, cols);
}
