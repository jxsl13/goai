//go:build blas && cgo && (darwin || linux)

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#else
#include <cblas.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
static inline uint32x4_t widen_checked(double *dst, const float *src, uint32x4_t largest) {
  float32x4_t x = vld1q_f32(src);
  vst1q_f64(dst, vcvt_f64_f32(vget_low_f32(x)));
  vst1q_f64(dst + 2, vcvt_high_f64_f32(x));
  // Drop the sign bit so infinity and NaNs sort above every finite value.
  return vmaxq_u32(largest, vshlq_n_u32(vreinterpretq_u32_f32(x), 1));
}

static int pack_rows(double *dst, const float *src, int rows, int dim,
                     int stride) {
  uint32x4_t a = vdupq_n_u32(0), b = a, c = a, d = a;
  uint32_t tail = 0;
  for (int i = 0; i < rows; ++i) {
    const float *row = src + (size_t)i * stride;
    double *packed = dst + (size_t)i * dim;
    int j = 0;
    for (; j + 15 < dim; j += 16) {
      a = widen_checked(packed + j, row + j, a);
      b = widen_checked(packed + j + 4, row + j + 4, b);
      c = widen_checked(packed + j + 8, row + j + 8, c);
      d = widen_checked(packed + j + 12, row + j + 12, d);
    }
    for (; j + 3 < dim; j += 4)
      a = widen_checked(packed + j, row + j, a);
    for (; j < dim; ++j) {
      uint32_t bits;
      memcpy(&bits, row + j, sizeof(bits));
      bits <<= 1;
      tail = bits > tail ? bits : tail;
      packed[j] = row[j];
    }
  }
  uint32x4_t largest = vmaxq_u32(vmaxq_u32(a, b), vmaxq_u32(c, d));
  const uint32_t infinity = 0xff000000u;
  return tail < infinity && vmaxvq_u32(largest) < infinity;
}

#else
// Pack only the visible features of each token. Check finiteness while
// widening so that padding and masked tokens are never read.
static int pack_rows(double *dst, const float *src, int rows, int dim,
                     int stride) {
  unsigned invalid = 0;
  for (int i = 0; i < rows; ++i) {
    const float *row = src + (size_t)i * stride;
    double *packed = dst + (size_t)i * dim;
    for (int d = 0; d < dim; ++d) {
      uint32_t bits;
      memcpy(&bits, row + d, sizeof(bits));
      invalid |= (bits & 0x7f800000u) == 0x7f800000u;
      packed[d] = row[d];
    }
  }
  return !invalid;
}

#endif

static double row_max(const double *x, int n) {
  double peak = -INFINITY;
#if defined(__APPLE__)
  vDSP_maxvD(x, 1, &peak, n);
#else
  for (int i = 0; i < n; ++i)
    peak = fmax(peak, x[i]);
#endif
  return peak;
}

static double exp_sum(double *x, int n, double peak) {
  double sum = 0;
#if defined(__APPLE__)
  for (int i = 0; i < n; ++i)
    x[i] -= peak;
  vvexp(x, x, &n);
  vDSP_sveD(x, 1, &sum, n);
#else
  for (int i = 0; i < n; ++i) {
    x[i] = exp(x[i] - peak);
    sum += x[i];
  }
#endif
  return sum;
}

// Each query head maintains the maximum, unnormalized softmax sum and
// weighted output over all tiles seen so far. A higher maximum rescales
// the preceding tiles before the next DGEMM adds its contribution.
// A nonzero packed_head_stride addresses previously widened, validated
// rows in a private head-major cache. The unit is double elements.
int host_blas_attention(const float *q, const void *k, const void *v,
                        float *out, double *scratch, const double *slopes,
                        int keys, int heads, int kv_heads, int dim,
                        int key_stride, int value_stride, int block, int tile,
                        double scale, size_t packed_head_stride) {
  int rep = heads / kv_heads;
  double *packed = scratch;
  double *scores = packed_head_stride ? scratch : packed + (size_t)tile * dim;
  double *query = scores + (size_t)block * tile;
  double *weighted = query + (size_t)block * dim;
  double *maxima = weighted + (size_t)block * dim;
  double *sums = maxima + block;
  for (int kv = 0; kv < kv_heads; ++kv) {
    for (int first = 0; first < rep;) {
      int rows = rep - first < block ? rep - first : block;
      int head = kv * rep + first;
      if (!pack_rows(query, q + (size_t)head * dim, rows, dim, dim))
        return 0;
      for (int h = 0; h < rows; ++h) {
        maxima[h] = -INFINITY;
        sums[h] = 0;
      }
      for (int start = 0; start < keys;) {
        int n = keys - start < tile ? keys - start : tile;
        const double *key_tile = packed;
        if (packed_head_stride) {
          key_tile = (const double *)k + (size_t)kv * packed_head_stride + (size_t)start * dim;
        } else if (!pack_rows(packed, (const float *)k + (size_t)start * key_stride + kv * dim, n, dim, key_stride)) {
          return 0;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, dim,
                    scale, query, dim, key_tile, dim, 0, scores, tile);
        for (int h = 0; h < rows; ++h) {
          double *row = scores + (size_t)h * tile;
          if (slopes) {
            for (int i = 0; i < n; ++i)
              row[i] += slopes[head + h] * (start + i - (keys - 1));
          }
          double peak = fmax(maxima[h], row_max(row, n));
          if (start && peak != maxima[h]) {
            double rescale = exp(maxima[h] - peak);
            sums[h] *= rescale;
            for (int d = 0; d < dim; ++d)
              weighted[(size_t)h * dim + d] *= rescale;
          }
          maxima[h] = peak;
          sums[h] += exp_sum(row, n, peak);
        }
        const double *value_tile = packed;
        if (packed_head_stride) {
          value_tile = (const double *)v + (size_t)kv * packed_head_stride + (size_t)start * dim;
        } else if (!pack_rows(packed, (const float *)v + (size_t)start * value_stride + kv * dim, n, dim, value_stride)) {
          return 0;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, dim, n, 1,
                    scores, tile, value_tile, dim, start ? 1 : 0, weighted, dim);
        start += n;
      }
      for (int h = 0; h < rows; ++h) {
        if (!(sums[h] > 0) || !isfinite(sums[h]))
          return 0;
        for (int d = 0; d < dim; ++d)
          out[(size_t)(head + h) * dim + d] =
              (float)(weighted[(size_t)h * dim + d] / sums[h]);
      }
      first += rows;
    }
  }
  return 1;
}
