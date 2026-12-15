// Standalone lifecycle stress. Link against team.c and compile with
// ThreadSanitizer.
#include "../kernels.h"
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <time.h>

int q8k_tile_bytes(int q6) { return q6 ? 8 : 4; }
void q8k_matvec(int q6, const uint8_t *weights, const q8k_activation *x,
                float *out, int tiles, int blocks) {
  size_t stride = (size_t)q8k_tile_bytes(q6) * blocks;
  if (tiles && weights[0] % 17 == 0) {
    struct timespec delay = {0, 200000};
    nanosleep(&delay, NULL);
  }
  for (int t = 0; t < tiles; ++t)
    for (int r = 0; r < 4; ++r)
      out[4 * t + r] = x[0].scale + weights[t * stride + r];
}
typedef struct {
  q8k_team *team;
  int id, width;
} caller;
static void *exercise(void *arg) {
  caller *c = arg;
  for (int j = 0; j < 180; ++j) {
    int tiles = c->width + ((j * 7) % 29), blocks = 1 + j % 4, q6 = j % 2;
    if (j % 2)
      tiles += 256;
    size_t stride = q8k_tile_bytes(q6) * blocks;
    uint8_t *w = malloc((size_t)tiles * stride);
    float *out = malloc((size_t)(4 * tiles + 2) * sizeof(float));
    assert(w && out);
    for (size_t i = 0; i < tiles * stride; ++i)
      w[i] = (uint8_t)(j + 3 * i + c->id);
    q8k_activation x[4] = {{0}};
    x[0].scale = (float)(c->id * 1000 + j);
    out[0] = out[4 * tiles + 1] = -1;
    int limit = 1 + (j + c->id) % c->width;
    if (j % 3 == 0) {
      q8k_team_run(c->team, q6, w, x, out + 1, tiles, blocks, limit);
    } else {
      int n0 = 1 + tiles / 3;
      int n2 = j % 3 == 2 ? (tiles - n0) / 2 : 0;
      int n1 = tiles - n0 - n2;
      q8k_team_run_group(c->team, x, blocks, limit,
                         q6, w, out + 1, n0,
                         q6, w + n0 * stride, out + 1 + 4 * n0, n1,
                         q6, w + (n0 + n1) * stride,
                         out + 1 + 4 * (n0 + n1), n2);
    }
    for (int t = 0; t < tiles; ++t)
      for (int r = 0; r < 4; ++r)
        assert(out[1 + 4 * t + r] == x[0].scale + w[t * stride + r]);
    assert(out[0] == -1 && out[4 * tiles + 1] == -1);
    free(out);
    free(w);
    if (j % 3 == 0)
      q8k_team_park_idle(c->team);
    if (j % 40 == 0) {
      struct timespec gap = {0, 3000000};
      nanosleep(&gap, NULL);
    }
  }
  return NULL;
}
typedef struct {
  _Atomic int calls;
  int visits[4097];
} row_check;

static void visit_rows(uintptr_t handle, int lo, int hi) {
  row_check *check = (row_check *)handle;
  assert(0 <= lo && lo < hi && hi <= 4097);
  atomic_fetch_add(&check->calls, 1);
  for (int i = lo; i < hi; ++i)
    ++check->visits[i];
}

static void check_rows(q8k_team *team, int grain) {
  row_check check = {0};
  int width = q8k_team_run_rows(team, visit_rows, (uintptr_t)&check, 4097, 8, grain);
  assert(width > 1);
  int calls = grain ? (4097 + grain - 1) / grain : width;
  assert(atomic_load(&check.calls) == calls);
  for (int i = 0; i < 4097; ++i)
    assert(check.visits[i] == 1);
}

int main(void) {
  assert(q8k_team_new(1, 0) == NULL);
  for (int cycle = 0; cycle < 16; ++cycle) {
    int width = 2 + cycle % 5;
    q8k_team *team = q8k_team_new(width, cycle % 2 ? (width + 1) / 2 : 0);
    assert(team);
    caller args[6];
    pthread_t threads[6];
    int callers = cycle % 7;
    for (int i = 0; i < callers; ++i) {
      args[i] = (caller){team, cycle * 10 + i, width};
      assert(pthread_create(&threads[i], NULL, exercise, &args[i]) == 0);
    }
    for (int i = 0; i < callers; ++i)
      assert(pthread_join(threads[i], NULL) == 0);
    q8k_team_free(team);
  }
  q8k_team *wide = q8k_team_new(8, 4);
  assert(wide);
  caller single = {wide, 0, 8};
  exercise(&single);
  check_rows(wide, 0);
  check_rows(wide, 64);
  q8k_team_free(wide);
}
