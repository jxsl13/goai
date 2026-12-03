//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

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
  int q6, tiles, blocks;
  size_t tile_bytes;
  const uint8_t *weights;
  const q8k_activation *activation;
  float *output;
} tile_job;

typedef struct {
  struct q8k_team *team;
  int index;
  pthread_t thread;
} member;

struct q8k_team {
  pthread_mutex_t park;
  pthread_cond_t available, finished;
  _Atomic uint64_t epoch;
  _Atomic int sleepers, remaining, joining;
  int stop, width;
  tile_job job;
  member members[];
};

int q8k_core_limit(void) {
#if defined(__APPLE__) && defined(__aarch64__)
  int n = 0;
  size_t bytes = sizeof(n);
  if (sysctlbyname("hw.perflevel0.logicalcpu", &n, &bytes, NULL, 0) == 0)
    return n;
#endif
  return 0;
}

// A single M2 Pro stream saturates weight reads with one performance
// cluster's worth of workers. Independent streams can use separate groups.
int q8k_group_limit(void) {
#if defined(__APPLE__) && defined(__aarch64__)
  char model[80];
  size_t bytes = sizeof(model);
  if (sysctlbyname("machdep.cpu.brand_string", model, &bytes, NULL, 0) == 0 &&
      strcmp(model, "Apple M2 Pro") == 0) {
    int n = 0;
    bytes = sizeof(n);
    if (sysctlbyname("hw.perflevel0.cpusperl2", &n, &bytes, NULL, 0) == 0)
      return n;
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

static void run_slice(q8k_team *t, int index) {
  const tile_job *j = &t->job;
  int begin = (int)((int64_t)index * j->tiles / t->width);
  int end = (int)((int64_t)(index + 1) * j->tiles / t->width);
  q8k_matvec(j->q6, j->weights + begin * j->tile_bytes, j->activation,
             j->output + 4 * begin, end - begin, j->blocks);
}

// The epoch publishes one immutable job to all members. A worker polls
// briefly between adjacent projections, then parks until a later epoch.
static uint64_t next_job(q8k_team *t, uint64_t previous) {
  uint64_t epoch = atomic_load_explicit(&t->epoch, memory_order_acquire);
  if (epoch != previous)
    return epoch;
  uint64_t deadline = now_ns() + 400000;
  do {
    for (int i = 0; i < 64; ++i) {
      relax_cpu();
      epoch = atomic_load_explicit(&t->epoch, memory_order_acquire);
      if (epoch != previous)
        return epoch;
    }
  } while (now_ns() < deadline);
  pthread_mutex_lock(&t->park);
  atomic_fetch_add(&t->sleepers, 1);
  while ((epoch = atomic_load(&t->epoch)) == previous)
    pthread_cond_wait(&t->available, &t->park);
  atomic_fetch_sub(&t->sleepers, 1);
  pthread_mutex_unlock(&t->park);
  return epoch;
}

static void *serve(void *arg) {
  member *m = arg;
  q8k_team *t = m->team;
  uint64_t previous = 0;
  for (;;) {
    previous = next_job(t, previous);
    if (t->stop)
      return NULL;
    run_slice(t, m->index);
    if (atomic_fetch_sub(&t->remaining, 1) == 1 && atomic_load(&t->joining)) {
      pthread_mutex_lock(&t->park);
      pthread_cond_signal(&t->finished);
      pthread_mutex_unlock(&t->park);
    }
  }
}

static void publish(q8k_team *t) {
  // Sequential consistency pairs publication with a worker's registration
  // as a sleeper. Either the worker sees the epoch or the caller wakes it.
  atomic_fetch_add(&t->epoch, 1);
  if (atomic_load(&t->sleepers)) {
    pthread_mutex_lock(&t->park);
    pthread_cond_broadcast(&t->available);
    pthread_mutex_unlock(&t->park);
  }
}

void q8k_team_free(q8k_team *t) {
  if (!t)
    return;
  t->stop = 1;
  publish(t);
  for (int i = 0; i < t->width - 1; ++i)
    pthread_join(t->members[i].thread, NULL);
  pthread_cond_destroy(&t->finished);
  pthread_cond_destroy(&t->available);
  pthread_mutex_destroy(&t->park);
  free(t);
}

q8k_team *q8k_team_new(int width) {
  if (width < 2)
    return NULL;
  q8k_team *t = calloc(1, sizeof(*t) + (size_t)(width - 1) * sizeof(member));
  if (!t)
    return NULL;
  if (pthread_mutex_init(&t->park, NULL) != 0) {
    free(t);
    return NULL;
  }
  if (pthread_cond_init(&t->available, NULL) != 0) {
    pthread_mutex_destroy(&t->park);
    free(t);
    return NULL;
  }
  if (pthread_cond_init(&t->finished, NULL) != 0) {
    pthread_cond_destroy(&t->available);
    pthread_mutex_destroy(&t->park);
    free(t);
    return NULL;
  }
  atomic_init(&t->epoch, 0);
  atomic_init(&t->sleepers, 0);
  atomic_init(&t->remaining, 0);
  atomic_init(&t->joining, 0);
  t->width = 1;
  for (int i = 1; i < width; ++i) {
    member *m = &t->members[i - 1];
    m->team = t;
    m->index = i;
    if (pthread_create(&m->thread, NULL, serve, m) != 0) {
      q8k_team_free(t);
      return NULL;
    }
    t->width++;
  }
  return t;
}

static void join_job(q8k_team *t) {
  if (atomic_load(&t->remaining) == 0)
    return;
  uint64_t deadline = now_ns() + 100000;
  do {
    for (int i = 0; i < 64; ++i) {
      relax_cpu();
      if (atomic_load(&t->remaining) == 0)
        return;
    }
  } while (now_ns() < deadline);
  pthread_mutex_lock(&t->park);
  atomic_store(&t->joining, 1);
  while (atomic_load(&t->remaining) != 0)
    pthread_cond_wait(&t->finished, &t->park);
  atomic_store(&t->joining, 0);
  pthread_mutex_unlock(&t->park);
}

void q8k_team_run(q8k_team *t, int q6, const uint8_t *weights,
                  const q8k_activation *x, float *dst, int tiles, int blocks) {
  t->job = (tile_job){
      q6, tiles, blocks, (size_t)blocks * q8k_tile_bytes(q6), weights, x, dst};
  atomic_store(&t->remaining, t->width - 1);
  publish(t);
  run_slice(t, 0);
  join_job(t);
  // All readers are finished before the Go buffers leave the cgo call.
  t->job = (tile_job){0};
}
