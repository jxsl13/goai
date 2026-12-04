//go:build blas && cgo && (darwin || linux)

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#if __has_include(<vecLib/thread_api.h>)
#include <vecLib/thread_api.h>
#define HOST_BLAS_THREAD_API 1
#endif
#else
#include <cblas.h>
#endif

// The largest absolute IEEE bit pattern also catches infinities and NaNs.
// Skip padding so unrelated values in a strided backing store do not affect
// dispatch. Use double for the contraction overflow bounds.
static float max_abs(const float *src, int rows, int width, int stride, int first, int end, int workers) {
  uint32_t peak = 0;
  int lo = (int)((int64_t)first * rows / workers);
  int hi = (int)((int64_t)end * rows / workers);
  for (int r = lo; r < hi; ++r) {
    const float *row = src + (size_t)r * stride;
    for (int j = 0; j < width; ++j) {
      uint32_t bits;
      memcpy(&bits, row + j, sizeof(bits));
      bits &= 0x7fffffff;
      if (bits > peak) peak = bits;
    }
  }
  float result;
  memcpy(&result, &peak, sizeof(result));
  return result;
}

int host_prefill_safe(const float *q, int qr, int qw, int qs, const float *k,
                      const float *v, int kr, int kw, int ks, int vs, double qk_limit,
                      double v_limit, int first, int end, int workers) {
  return max_abs(q, qr, qw, qs, first, end, workers) <= qk_limit &&
         max_abs(k, kr, kw, ks, first, end, workers) <= qk_limit &&
         max_abs(v, kr, kw, vs, first, end, workers) <= v_limit;
}

int host_prefill_parallel(void) {
#ifdef __APPLE__
#ifdef HOST_BLAS_THREAD_API
  if (__builtin_available(macOS 15.0, *)) return 1;
#endif
  return 0;
#else
  return openblas_get_num_threads() == 1 && openblas_get_parallel() == OPENBLAS_THREAD;
#endif
}

static float softmax_sum(float *row, int n) {
  float peak = -INFINITY, sum = 0;
#ifdef __APPLE__
  vDSP_maxv(row, 1, &peak, n);
  peak = -peak;
  vDSP_vsadd(row, 1, &peak, row, 1, n);
  vvexpf(row, row, &n);
  vDSP_sve(row, 1, &sum, n);
#else
  for (int i = 0; i < n; ++i) peak = fmaxf(peak, row[i]);
  for (int i = 0; i < n; ++i) {
    row[i] = expf(row[i] - peak);
    sum += row[i];
  }
#endif
  return sum;
}

static void prompt_bands(const float *q, const float *k, const float *v, float *out,
                         float *scores, int queries, int keys, int heads, int kv_heads,
                         int dim, int qs, int ks, int vs, int band, int first, int end,
                         int causal, float scale) {
  int bands = 1 + (queries - 1) / band, rep = heads / kv_heads;
  int width = heads * dim;
  float *inverse = scores + (size_t)band * keys;
  for (int job = first; job < end; ++job) {
    int head = (job / bands) % heads, batch = (job / bands) / heads;
    int start = (job % bands) * band;
    int rows = queries - start < band ? queries - start : band;
    int visible = causal ? (keys - queries) + start + rows : keys;
    size_t qrow = (size_t)batch * queries + start, krow = (size_t)batch * keys;
    int feature = head * dim, kv_feature = (head / rep) * dim;
    float *output = out + qrow * width + feature;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, visible, dim,
                scale, q + qrow * qs + feature, qs, k + krow * ks + kv_feature,
                ks, 0, scores, visible);
    for (int i = 0; i < rows; ++i) {
      int n = causal ? visible - (rows - 1 - i) : visible;
      float *row = scores + (size_t)i * visible;
      inverse[i] = 1 / softmax_sum(row, n);
      memset(row + n, 0, (size_t)(visible - n) * sizeof(float));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, dim, visible,
                1, scores, visible, v + krow * vs + kv_feature, vs, 0, output, width);
    for (int i = 0; i < rows; ++i) {
      float *row = output + (size_t)i * width;
      for (int j = 0; j < dim; ++j) row[j] *= inverse[i];
    }
  }
}

void host_prefill(const float *q, const float *k, const float *v, float *out,
                  float *scratch, int queries, int keys, int heads, int kv_heads,
                  int dim, int qs, int ks, int vs, int band, int first, int end,
                  int causal, float scale) {
  // Accelerate's mode is thread-local. Restore the caller's setting on
  // this same native thread before the cgo call returns.
#ifdef HOST_BLAS_THREAD_API
  enum BLAS_THREADING old = BLAS_THREADING_MULTI_THREADED;
  if (__builtin_available(macOS 15.0, *)) {
    old = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
  }
#endif
  prompt_bands(q, k, v, out, scratch, queries, keys, heads, kv_heads, dim, qs,
               ks, vs, band, first, end, causal, scale);
#ifdef HOST_BLAS_THREAD_API
  if (__builtin_available(macOS 15.0, *)) BLASSetThreading(old);
#endif
}
