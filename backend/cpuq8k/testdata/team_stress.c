// Standalone lifecycle stress. Link against team.c and compile with
// ThreadSanitizer.
#include "../kernels.h"
#include <assert.h>
#include <stdlib.h>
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
int main(void) {
  assert(q8k_team_new(1) == NULL);
  for (int cycle = 0; cycle < 16; ++cycle) {
    int width = 2 + cycle % 5;
    q8k_team *team = q8k_team_new(width);
    assert(team);
    for (int j = 0; j < (cycle % 4 ? 240 : 0); ++j) {
      int tiles = width + ((j * 7) % 29), blocks = 1 + j % 4, q6 = j % 2;
      size_t stride = q8k_tile_bytes(q6) * blocks;
      uint8_t *w = malloc((size_t)tiles * stride);
      float *out = malloc((size_t)(4 * tiles + 2) * sizeof(float));
      assert(w && out);
      for (size_t i = 0; i < tiles * stride; ++i)
        w[i] = (uint8_t)(j + 3 * i);
      q8k_activation x[4] = {{0}};
      x[0].scale = (float)(cycle * 1000 + j);
      out[0] = out[4 * tiles + 1] = -1;
      q8k_team_run(team, q6, w, x, out + 1, tiles, blocks);
      for (int t = 0; t < tiles; ++t)
        for (int r = 0; r < 4; ++r)
          assert(out[1 + 4 * t + r] == x[0].scale + w[t * stride + r]);
      assert(out[0] == -1 && out[4 * tiles + 1] == -1);
      free(out);
      free(w);
      if (j % 40 == 0) {
        struct timespec gap = {0, 3000000};
        nanosleep(&gap, NULL);
      }
    }
    q8k_team_free(team);
  }
}
