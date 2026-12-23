//go:build cgo && (arm64 || amd64) && (darwin || linux)

#include "kernels.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#endif

typedef struct {
  int q6, tiles;
  size_t tile_bytes;
  const uint8_t *weights;
  float *output;
} projection;

#ifdef GOAI_Q8K_FFN
typedef struct {
  q8k_team *team;
  q8k_activation *hidden;
  _Atomic int pending, failed, next_hidden, next_output;
} ffn_work;
#ifdef GOAI_Q8K_I8MM
typedef struct {
  ffn_work base;
  int8_t *hidden_packed;
} ffn_batch_work;
#endif
#endif

typedef struct {
  const projection *projections;
  int count, tiles, blocks, width;
  const q8k_activation *activation;
#ifdef GOAI_Q8K_I8MM
  int rows;
  const int8_t *packed_input;
#endif
  _Atomic int remaining;
  _Atomic size_t next_tile;
  int grain;
  q8k_row_runner run_rows;
  uintptr_t row_handle;
#ifdef GOAI_Q8K_FFN
  ffn_work *ffn;
#endif
} tile_job;

typedef struct {
  struct q8k_team *team;
  _Atomic(tile_job *) job;
  int index, slot;
  _Atomic int sleeping;
  pthread_cond_t available;
  pthread_t thread;
} member;

struct q8k_team {
  pthread_mutex_t dispatch, park;
  pthread_cond_t finished, capacity;
  _Atomic int callers, joiners, computing, queued, park_idle;
  int width, created, group_limit;
  member members[];
};

static tile_job shutdown_job;

int q8k_core_limit(void) {
#if defined(__APPLE__) && defined(__aarch64__)
  int n = 0;
  size_t bytes = sizeof(n);
  if (sysctlbyname("hw.perflevel0.logicalcpu", &n, &bytes, NULL, 0) == 0)
    return n;
#endif
  return 0;
}

// A single M2 Pro stream can keep smaller projections on one performance
// cluster. Report that cluster's L2 capacity alongside the worker limit.
int q8k_group_limit(uint32_t *cache_bytes) {
  *cache_bytes = 0;
#if defined(__APPLE__) && defined(__aarch64__)
  char model[80];
  size_t bytes = sizeof(model);
  if (sysctlbyname("machdep.cpu.brand_string", model, &bytes, NULL, 0) == 0 &&
      strcmp(model, "Apple M2 Pro") == 0) {
    int n = 0;
    bytes = sizeof(n);
    if (sysctlbyname("hw.perflevel0.cpusperl2", &n, &bytes, NULL, 0) == 0) {
      bytes = sizeof(*cache_bytes);
      if (sysctlbyname("hw.perflevel0.l2cachesize", cache_bytes, &bytes, NULL, 0) !=
              0 ||
          bytes != sizeof(*cache_bytes))
        *cache_bytes = 0;
      return n;
    }
  }
#endif
  return 0;
}

static uint64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static inline void relax_cpu(void) {
#ifdef __aarch64__
  __asm__ volatile("yield");
#else
  __asm__ volatile("pause");
#endif
}

#ifdef GOAI_Q8K_I8MM
void q8k_matmat_i8mm(int q6, const uint8_t *weights, const q8k_activation *x,
                     const int8_t *input, float *dst, int tiles, int blocks,
                     int rows, int stride);
#endif

static void run_range(const tile_job *j, int begin, int end) {
  if (j->run_rows) {
    j->run_rows(j->row_handle, begin, end);
    return;
  }
  for (int i = 0; i < j->count && end > 0; i++) {
    const projection *p = &j->projections[i];
    int lo = begin > 0 ? begin : 0;
    int hi = end < p->tiles ? end : p->tiles;
    if (lo < hi) {
#ifdef GOAI_Q8K_I8MM
      if (j->rows != 0)
        q8k_matmat_i8mm(p->q6, p->weights + lo * p->tile_bytes,
                       j->activation, j->packed_input,
                       p->output + (size_t)4 * lo, hi - lo, j->blocks,
                       j->rows, 4*p->tiles);
      else
#endif
        q8k_matvec(p->q6, p->weights + lo * p->tile_bytes, j->activation,
                   p->output + (size_t)4 * lo, hi - lo, j->blocks);
    }
    begin -= p->tiles;
    end -= p->tiles;
  }
}

#ifdef GOAI_Q8K_FFN
enum { ffn_waiting = 1 << 30 };

// Each participant publishes its quantized blocks before entering the barrier.
// The final arrival lets all workers begin reading the complete activation.
static void ffn_barrier(ffn_work *work) {
  int old = atomic_fetch_sub(&work->pending, 1);
  if (old == 1)
    return;
  q8k_team *team = work->team;
  if (old == (ffn_waiting | 1)) {
    pthread_mutex_lock(&team->park);
    pthread_cond_broadcast(&team->finished);
    pthread_mutex_unlock(&team->park);
    return;
  }
  uint64_t deadline = now_ns() + 100000;
  do {
    for (int i = 0; i < 64; ++i) {
      if ((atomic_load(&work->pending) & ~ffn_waiting) == 0)
        return;
      relax_cpu();
    }
  } while (now_ns() < deadline);
  pthread_mutex_lock(&team->park);
  atomic_fetch_or(&work->pending, ffn_waiting);
  while (atomic_load(&work->pending) != ffn_waiting)
    pthread_cond_wait(&team->finished, &team->park);
  pthread_mutex_unlock(&team->park);
}

static void run_ffn(tile_job *j) {
  ffn_work *work = j->ffn;
  const projection *gate = &j->projections[0], *up = &j->projections[1],
                   *down = &j->projections[2];
  enum { rows_per_block = 256, tiles_per_block = rows_per_block / 4 };
  int hidden_blocks = gate->tiles / tiles_per_block;
  while (!atomic_load_explicit(&work->failed, memory_order_relaxed)) {
    int block = atomic_fetch_add_explicit(&work->next_hidden, 1,
                                          memory_order_relaxed);
    if (block >= hidden_blocks)
      break;
    int tile = block * tiles_per_block, row = block * rows_per_block;
    q8k_matvec(gate->q6, gate->weights + tile * gate->tile_bytes,
               j->activation, gate->output + row, tiles_per_block, j->blocks);
    q8k_matvec(up->q6, up->weights + tile * up->tile_bytes, j->activation,
               up->output + row, tiles_per_block, j->blocks);
    if (!goai_swiglu_f64(gate->output + row, up->output + row, rows_per_block) ||
        !q8k_quantize(gate->output + row, work->hidden + block, 1))
      atomic_store_explicit(&work->failed, 1, memory_order_relaxed);
  }
  ffn_barrier(work);
  if (atomic_load_explicit(&work->failed, memory_order_relaxed))
    return;
  for (;;) {
    int lo = atomic_fetch_add_explicit(&work->next_output, tiles_per_block,
                                       memory_order_relaxed);
    if (lo >= down->tiles)
      return;
    int count = down->tiles - lo < tiles_per_block ? down->tiles - lo
                                                  : tiles_per_block;
    q8k_matvec(down->q6, down->weights + lo * down->tile_bytes, work->hidden,
               down->output + 4 * lo, count, hidden_blocks);
  }
}
#ifdef GOAI_Q8K_I8MM

// Pack the activation pairs for one hidden block. An odd tail row remains
// in the ordinary quantized activation buffer.
static void pack_hidden_block(int8_t *packed, const q8k_activation *hidden,
                              int blocks, int block, int rows) {
  for (int pair = 0; pair < rows / 2; ++pair) {
    const int8_t *a = hidden[(2 * pair) * blocks + block].qs;
    const int8_t *b = hidden[(2 * pair + 1) * blocks + block].qs;
    int8_t *dst = packed + (pair * blocks + block) * 512;
    for (int i = 0; i < 256; i += 8, dst += 16) {
      memcpy(dst, a + i, 8);
      memcpy(dst + 8, b + i, 8);
    }
  }
}

static inline __attribute__((always_inline)) void run_ffn_batch(tile_job *j, int rows) {
  ffn_work *work = j->ffn;
  int8_t *hidden_packed = ((ffn_batch_work *)work)->hidden_packed;
  const projection *gate = &j->projections[0], *up = &j->projections[1],
                   *down = &j->projections[2];
  enum { rows_per_block = 256, tiles_per_block = rows_per_block / 4 };
  const int hidden_blocks = gate->tiles / tiles_per_block;
  // Producers keep their gate and up block private. Only the exact Q8_K
  // hidden activations cross the barrier into the down projection.
  float gate_block[rows * rows_per_block], up_block[rows * rows_per_block];
  while (!atomic_load_explicit(&work->failed, memory_order_relaxed)) {
    int b = atomic_fetch_add_explicit(&work->next_hidden, 1, memory_order_relaxed);
    if (b >= hidden_blocks)
      break;
    int tile = b * tiles_per_block;
    q8k_matmat_i8mm(gate->q6, gate->weights + tile * gate->tile_bytes,
                   j->activation, j->packed_input, gate_block, tiles_per_block,
                   j->blocks, rows, rows_per_block);
    q8k_matmat_i8mm(up->q6, up->weights + tile * up->tile_bytes,
                   j->activation, j->packed_input, up_block, tiles_per_block,
                   j->blocks, rows, rows_per_block);
    for (int r = 0; r < rows; ++r) {
      int at = r * rows_per_block;
      if (!goai_swiglu_f64(gate_block + at, up_block + at, rows_per_block) ||
          !q8k_quantize(gate_block + at, work->hidden + r * hidden_blocks + b, 1)) {
        atomic_store_explicit(&work->failed, 1, memory_order_relaxed);
        break;
      }
    }
    if (!atomic_load_explicit(&work->failed, memory_order_relaxed))
      pack_hidden_block(hidden_packed, work->hidden, hidden_blocks, b, rows);
  }
  ffn_barrier(work);
  if (atomic_load_explicit(&work->failed, memory_order_relaxed))
    return;
  for (;;) {
    int lo = atomic_fetch_add_explicit(&work->next_output, tiles_per_block,
                                       memory_order_relaxed);
    if (lo >= down->tiles)
      return;
    int count = down->tiles - lo < tiles_per_block ? down->tiles - lo
                                                  : tiles_per_block;
    q8k_matmat_i8mm(down->q6, down->weights + lo * down->tile_bytes,
                   work->hidden, hidden_packed, down->output + 4 * lo,
                   count, hidden_blocks, rows, down->tiles * 4);
  }
}

// Keep the row count constant for both scratch layouts and activation loops.
static __attribute__((noinline)) void run_ffn_two_rows(tile_job *j) {
  run_ffn_batch(j, 2);
}

static __attribute__((noinline)) void run_ffn_four_rows(tile_job *j) {
  run_ffn_batch(j, 4);
}

static __attribute__((noinline)) void run_ffn_prefill_rows(tile_job *j) {
  run_ffn_batch(j, j->rows);
}

#endif

#endif

static void run_slice(tile_job *j, int index) {
#ifdef GOAI_Q8K_FFN
  if (j->ffn) {
#ifdef GOAI_Q8K_I8MM
    if (__builtin_expect(j->rows > 1, 0)) {
      if (j->rows == 2)
        run_ffn_two_rows(j);
      else if (j->rows == 4)
        run_ffn_four_rows(j);
      else
        run_ffn_prefill_rows(j);
      return;
    }
#endif
    run_ffn(j);
    return;
  }
#endif
  if (j->grain > 0) {
    for (;;) {
      size_t begin = atomic_fetch_add_explicit(&j->next_tile, j->grain,
                                               memory_order_relaxed);
      if (begin >= (size_t)j->tiles)
        return;
      size_t end = begin + j->grain;
      run_range(j, (int)begin, end < (size_t)j->tiles ? (int)end : j->tiles);
    }
  }
  int begin = (int)((int64_t)index * j->tiles / j->width);
  int end = (int)((int64_t)(index + 1) * j->tiles / j->width);
  run_range(j, begin, end);
}

static tile_job *next_job(member *m, int park_now) {
  tile_job *j = atomic_load_explicit(&m->job, memory_order_acquire);
  if (j)
    return j;
  q8k_team *t = m->team;
  uint64_t idle_spin_ns = 400000;
#if defined(__APPLE__) && defined(__aarch64__)
  // Wide M2 Pro teams share the performance cores with Go attention.
  // Yield the idle cores sooner between native projection jobs.
  if (t->group_limit && t->width >= 8)
    idle_spin_ns = 125000;
#endif
  uint64_t deadline = now_ns() + idle_spin_ns;
  // Callers also compute. Park surplus helpers immediately when independent
  // projections are already occupying the available CPUs.
  while (!park_now && !atomic_load_explicit(&t->park_idle, memory_order_relaxed) &&
         m->slot < t->width - atomic_load_explicit(&t->callers,
                                                   memory_order_relaxed) &&
         now_ns() < deadline) {
    for (int i = 0; i < 64; i++) {
      relax_cpu();
      j = atomic_load_explicit(&m->job, memory_order_acquire);
      if (j)
        return j;
    }
  }
  pthread_mutex_lock(&t->park);
  atomic_store(&m->sleeping, 1);
  while (!(j = atomic_load(&m->job)))
    pthread_cond_wait(&m->available, &t->park);
  atomic_store(&m->sleeping, 0);
  pthread_mutex_unlock(&t->park);
  return j;
}

// A caller counts as a participant while computing its own slice. Let
// queued requests claim a CPU as soon as any slice finishes.
static void release_cpu(q8k_team *t) {
  atomic_fetch_sub(&t->computing, 1);
  if (atomic_load(&t->queued)) {
    pthread_mutex_lock(&t->dispatch);
    pthread_cond_signal(&t->capacity);
    pthread_mutex_unlock(&t->dispatch);
  }
}

static void *serve(void *arg) {
  member *m = arg;
  q8k_team *t = m->team;
  int park_now = 0;
  for (;;) {
    tile_job *j = next_job(m, park_now);
    if (j == &shutdown_job)
      return NULL;
    run_slice(j, m->index);
    // A wide standalone projection can borrow the other performance
    // cluster. Park those extra helpers before the next narrow job.
    park_now = j->count == 1 && j->grain > 0 && j->width > t->group_limit &&
        m->slot >= t->group_limit - 1;
    atomic_store(&m->job, NULL);
    release_cpu(t);
    // The last decrement lets the caller return. Access only the team
    // after that point; the job lives on the caller's stack.
    if (atomic_fetch_sub(&j->remaining, 1) == 1 && atomic_load(&t->joiners)) {
      pthread_mutex_lock(&t->park);
      pthread_cond_broadcast(&t->finished);
      pthread_mutex_unlock(&t->park);
    }
  }
}

// A worker either observes the new job or registers as a sleeper before
// publication. Wake only assigned members, including on partially used teams.
static void publish(member *m, tile_job *j) {
  atomic_store(&m->job, j);
  if (atomic_load(&m->sleeping)) {
    pthread_mutex_lock(&m->team->park);
    pthread_cond_signal(&m->available);
    pthread_mutex_unlock(&m->team->park);
  }
}

// Assigned jobs still run. Idle helpers observe this hint on their next
// polling check and park until a subsequent projection publishes work.
void q8k_team_park_idle(q8k_team *t) {
  atomic_store_explicit(&t->park_idle, 1, memory_order_relaxed);
}

void q8k_team_free(q8k_team *t) {
  if (!t)
    return;
  for (int i = 0; i < t->created; ++i)
    publish(&t->members[i], &shutdown_job);
  for (int i = 0; i < t->created; ++i) {
    pthread_join(t->members[i].thread, NULL);
    pthread_cond_destroy(&t->members[i].available);
  }
  pthread_cond_destroy(&t->capacity);
  pthread_cond_destroy(&t->finished);
  pthread_mutex_destroy(&t->park);
  pthread_mutex_destroy(&t->dispatch);
  free(t);
}

q8k_team *q8k_team_new(int width, int group_limit) {
  if (width < 2)
    return NULL;
  q8k_team *t = calloc(1, sizeof(*t) + (size_t)(width - 1) * sizeof(member));
  if (!t)
    return NULL;
  if (pthread_mutex_init(&t->dispatch, NULL) != 0)
    goto free_team;
  if (pthread_mutex_init(&t->park, NULL) != 0)
    goto destroy_dispatch;
  if (pthread_cond_init(&t->finished, NULL) != 0)
    goto destroy_park;
  if (pthread_cond_init(&t->capacity, NULL) != 0) {
    pthread_cond_destroy(&t->finished);
    goto destroy_park;
  }
  atomic_init(&t->park_idle, 0);
  atomic_init(&t->computing, 0);
  atomic_init(&t->queued, 0);
  atomic_init(&t->callers, 0);
  atomic_init(&t->joiners, 0);
  t->width = width;
  t->group_limit = group_limit;
  for (int i = 1; i < width; ++i) {
    member *m = &t->members[i - 1];
    m->team = t;
    m->slot = i - 1;
    atomic_init(&m->sleeping, 0);
    if (pthread_cond_init(&m->available, NULL) != 0) {
      q8k_team_free(t);
      return NULL;
    }
    atomic_init(&m->job, NULL);
    if (pthread_create(&m->thread, NULL, serve, m) != 0) {
      pthread_cond_destroy(&m->available);
      q8k_team_free(t);
      return NULL;
    }
    t->created++;
  }
  return t;

destroy_park:
  pthread_mutex_destroy(&t->park);
destroy_dispatch:
  pthread_mutex_destroy(&t->dispatch);
free_team:
  free(t);
  return NULL;
}

static void join_job(q8k_team *t, tile_job *j) {
  if (atomic_load(&j->remaining) == 0)
    return;
  uint64_t deadline = now_ns() + 100000;
  do {
    for (int i = 0; i < 64; ++i) {
      relax_cpu();
      if (atomic_load(&j->remaining) == 0)
        return;
    }
  } while (now_ns() < deadline);
  pthread_mutex_lock(&t->park);
  atomic_fetch_add(&t->joiners, 1);
  while (atomic_load(&j->remaining) != 0)
    pthread_cond_wait(&t->finished, &t->park);
  atomic_fetch_sub(&t->joiners, 1);
  pthread_mutex_unlock(&t->park);
}

static int minimum(int a, int b) { return a < b ? a : b; }

static void q8k_dispatch(q8k_team *t, tile_job *j, int limit) {
  pthread_mutex_lock(&t->dispatch);
  atomic_store_explicit(&t->park_idle, 0, memory_order_relaxed);
  atomic_fetch_add_explicit(&t->callers, 1, memory_order_relaxed);
  if (atomic_load(&t->computing) >= t->width) {
    atomic_fetch_add(&t->queued, 1);
    while (atomic_load(&t->computing) >= t->width)
      pthread_cond_wait(&t->capacity, &t->dispatch);
    atomic_fetch_sub(&t->queued, 1);
  }
  int active = atomic_load_explicit(&t->callers, memory_order_relaxed),
      busy = 0;
  for (int i = 0; i < t->width - 1; ++i)
    if (atomic_load(&t->members[i].job))
      busy++;
  int helpers =
      minimum(minimum(limit, t->width / active) - 1, t->width - 1 - busy);
  helpers = minimum(helpers, t->width - atomic_load(&t->computing) - 1);
  if (helpers < 0)
    helpers = 0;
  j->width = helpers + 1;
  atomic_fetch_add(&t->computing, j->width);
  atomic_init(&j->remaining, helpers);
#ifdef GOAI_Q8K_FFN
  if (j->ffn)
    atomic_init(&j->ffn->pending, helpers + 1);
#endif
  // Large decode projections have enough tiles for faster participants to
  // take extra work when another participant is descheduled or runs slower.
  int grain = j->run_rows ? j->grain : 64;
  int single_row = 1;
#ifdef GOAI_Q8K_I8MM
  single_row = j->rows == 0;
#endif
  if (t->group_limit && single_row && grain > 0 && helpers > 0 && active == 1 &&
      j->tiles / 4 >= grain) {
    j->grain = grain;
    atomic_init(&j->next_tile, 0);
  } else {
    j->grain = 0;
  }
  int assigned = 0;
  for (int i = 0; assigned < helpers; ++i) {
    member *m = &t->members[i];
    if (atomic_load(&m->job))
      continue;
    m->index = ++assigned;
    publish(m, j);
  }
  pthread_mutex_unlock(&t->dispatch);
  run_slice(j, 0);
  release_cpu(t);
  join_job(t, j);
  atomic_fetch_sub_explicit(&t->callers, 1, memory_order_relaxed);
}

int q8k_team_run_rows(q8k_team *team, q8k_row_runner run, uintptr_t handle,
                      int rows, int limit, int grain) {
  tile_job job = {.tiles = rows, .grain = grain, .run_rows = run, .row_handle = handle};
  q8k_dispatch(team, &job, limit);
  return job.width;
}

static projection q8k_projection(int q6, const uint8_t *weights, float *output,
                                 int tiles, int blocks) {
  return (projection){q6, tiles, (size_t)blocks * q8k_tile_bytes(q6), weights,
                      output};
}

#ifdef GOAI_Q8K_FFN
int q8k_team_run_ffn(q8k_team *team, const q8k_activation *x,
                    q8k_activation *hidden, int blocks, int hidden_blocks,
                    int limit, int q0, const uint8_t *w0, float *d0, int n0,
                    int q1, const uint8_t *w1, float *d1, int n1, int q2,
                    const uint8_t *w2, float *d2, int n2) {
  projection p[] = {q8k_projection(q0, w0, d0, n0, blocks),
                    q8k_projection(q1, w1, d1, n1, blocks),
                    q8k_projection(q2, w2, d2, n2, hidden_blocks)};
  ffn_work work = {.team = team, .hidden = hidden};
  tile_job j = {.projections = p, .count = 3, .tiles = n0,
                .blocks = blocks, .activation = x, .ffn = &work};
  q8k_dispatch(team, &j, limit);
  return !atomic_load_explicit(&work.failed, memory_order_relaxed);
}
#ifdef GOAI_Q8K_I8MM
int q8k_team_run_ffn_batch(q8k_team *team, const q8k_activation *x,
                           const int8_t *packed, q8k_activation *hidden,
                           int8_t *hidden_packed, int blocks, int hidden_blocks,
                           int rows, int limit, int q0, const uint8_t *w0, int n0,
                           int q1, const uint8_t *w1, int n1, int q2,
                           const uint8_t *w2, float *d2, int n2) {
  projection p[] = {q8k_projection(q0, w0, NULL, n0, blocks),
                    q8k_projection(q1, w1, NULL, n1, blocks),
                    q8k_projection(q2, w2, d2, n2, hidden_blocks)};
  ffn_batch_work work = {.base = {.team = team, .hidden = hidden},
                         .hidden_packed = hidden_packed};
  tile_job j = {.projections = p, .count = 3, .tiles = n0, .blocks = blocks,
                .activation = x, .ffn = &work.base, .rows = rows, .packed_input = packed};
  q8k_dispatch(team, &j, limit);
  return !atomic_load_explicit(&work.base.failed, memory_order_relaxed);
}
#endif

#endif

void q8k_team_run(q8k_team *t, int q6, const uint8_t *weights,
                  const q8k_activation *x, float *dst, int tiles, int blocks,
                  int limit) {
  projection p = q8k_projection(q6, weights, dst, tiles, blocks);
  tile_job j = {.projections = &p, .count = 1, .tiles = tiles,
                .blocks = blocks, .activation = x};
  q8k_dispatch(t, &j, limit);
}

void q8k_team_run_group(q8k_team *t, const q8k_activation *x, int blocks,
                        int limit, int q0, const uint8_t *w0, float *d0, int n0,
                        int q1, const uint8_t *w1, float *d1, int n1, int q2,
                        const uint8_t *w2, float *d2, int n2) {
  projection p[] = {q8k_projection(q0, w0, d0, n0, blocks),
                    q8k_projection(q1, w1, d1, n1, blocks),
                    q8k_projection(q2, w2, d2, n2, blocks)};
  tile_job j = {.projections = p, .count = n2 > 0 ? 3 : 2,
                .tiles = n0 + n1 + n2, .blocks = blocks, .activation = x};
  q8k_dispatch(t, &j, limit);
}

#ifdef GOAI_Q8K_I8MM
void q8k_team_run_i8mm(q8k_team *t, int q6, const uint8_t *weights,
                      const q8k_activation *x, const int8_t *packed_input,
                      float *dst, int tiles, int blocks, int rows, int limit) {
  projection p = q8k_projection(q6, weights, dst, tiles, blocks);
  tile_job j = {.projections = &p, .count = 1, .tiles = tiles,
                .blocks = blocks, .activation = x, .rows = rows,
                .packed_input = packed_input};
  q8k_dispatch(t, &j, limit);
}
void q8k_team_run_group_i8mm(q8k_team *t, const q8k_activation *x, const int8_t *input,
                            int blocks, int rows, int limit,
                            int q0, const uint8_t *w0, float *d0, int n0,
                            int q1, const uint8_t *w1, float *d1, int n1,
                            int q2, const uint8_t *w2, float *d2, int n2) {
  projection p[] = {q8k_projection(q0, w0, d0, n0, blocks),
                    q8k_projection(q1, w1, d1, n1, blocks),
                    q8k_projection(q2, w2, d2, n2, blocks)};
  tile_job j = {.projections = p, .count = n2 > 0 ? 3 : 2,
                .tiles = n0 + n1 + n2, .blocks = blocks, .activation = x,
                .rows = rows, .packed_input = input};
  q8k_dispatch(t, &j, limit);
}
#endif
