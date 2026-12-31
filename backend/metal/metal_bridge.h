// Metal/MPS bridge for the optional metal backend (§T20). Compiled only under
// `-tags metal` on darwin with cgo. Synchronous API: each call commits and
// waits (async batching is a later optimization; §V14 keeps the interface safe).
#ifndef GOAI_METAL_BRIDGE_H
#define GOAI_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

// Copies the embedded MSL source for lazy compilation on supported devices.
void mtl_set_q4k_mm_source(const char *source, size_t length);
int mtl_expert_weights_supported(size_t maxBuffer, size_t workingSet);
void *mtl_map_weight_pages(void *pages, size_t length);
int mtl_shared_kv_supported(const char *, size_t);
int mtl_shared_kv(const float *, const float *, size_t, const float *, size_t, const uint32_t *, const float *, float *, uint32_t, uint32_t, uint32_t);
int mtl_grouped_prompt_supported(int);
int mtl_grouped_prompt(int, void *, size_t, const float *, float *, uint32_t, uint32_t, uint32_t, uint32_t);
int mtl_prepare_iq_experts(const char *source, size_t length);
int mtl_prepare_iq_tiles(const char *source, size_t length);
int mtl_iq_experts(const float *x, const uint32_t *routes, float *out,
    uint32_t rows, uint32_t count, uint32_t tiles, uint32_t dim, uint32_t hidden, float limit,
    void *gate, size_t goff, void *up, size_t uoff, void *down, size_t doff);
void *mtl_share_mlx4_bank(void *pages, size_t length, uintptr_t token);
void *mtl_expert_weights_new(size_t bytes, size_t maxBuffer, size_t workingSet);
void mtl_expert_weights_set(void *handle, size_t offset, const void *bytes, size_t length);
int mtl_experts_q4k(void *gateW, size_t gateOffset, void *upW, size_t upOffset, void *downW, size_t downOffset, const float *x, const int32_t *tokens,
                    const int32_t *tileInfo, const int32_t *mapping, const float *coeff, float *out,
                    int rows, int tilesCount, int dim, int hidden, int topK, size_t workingSet);
void mtl_set_resident_moe_source(const char *source, size_t length);
int mtl_q8_prefill_f32_available(void);
int mtl_mlx4_prompt_groups(int rows);
int mtl_resident_moe_available(int gateType, int downType, int hidden);
int mtl_record_shared_expert(void *rec, void *input, void *gate, void *update, void *dst, int rows);
int mtl_recorder_moe_row_axpy(void *rec, void *dst, void *src, void *weights, int rows, int cols, int barrierBefore);
int mtl_record_mlx4_shared_moe(void *rec, void *xh, void *logitsH, void *dstH,
                               void *gate, void *up, void *down, void *sharedGate, void *sharedUp,
                               void *sharedDown, void *scalar, int barrierBefore);
int mtl_recorder_moe_add(void *rec, void *xh, void *logitsH, void *dstH, void *biasH,
                        void *gateH, size_t gateOffset, void *upH, size_t upOffset, void *downH, size_t downOffset,
                        void *gateBias, void *upBias, void *downBias,
                        int batchRows, int firstRow, int rows, int dim, int hidden, int experts, int topK, int gateType, int downType,
                        int raw, int sigmoid, float scale, int squared, int groupedPrefill, int barrierBefore);
// Expert weights of one layer that share a bank with fewer slots than experts.
// The bank holds all gate matrices, then the up and the down matrices.
typedef struct {
    void *weights;
    size_t up, down; // byte offsets
    int dim, hidden, gateType, downType;
} ExpertStreamBank;
// One batch of tokens. The host reads the selected experts from plan and
// replaces them with slots. Offsets are in bytes.
typedef struct {
    void *plan;   // shared: selections at 0, then the areas below
    size_t factors, tokens, mapping, tiles, grids;
    void *values; // private: activations at 0, expert outputs at outputs
    size_t outputs;
    int firstRow, rows, topK;
    int grouped;  // use tokens, mapping, tiles and grids
} ExpertStreamBatch;
int mtl_expert_stream_available(int gateType, int downType, int dim, int hidden);
int mtl_expert_stream_groups(int gateType, int downType, int dim, int hidden, int experts, int topK, int rows, int batchRows);
void *mtl_expert_stream_values(size_t bytes);
void *mtl_buffer_contents(void *buffer);
void *mtl_shared_event_new(void);
void mtl_shared_event_free(void *event);
int mtl_shared_event_wait(void *event, uint64_t value, uint64_t ms);
void mtl_shared_event_signal(void *event, uint64_t value);
// Computes the last tail channels of gate and up on the CPU. The command
// buffer raises event to value once x is ready and waits for value + 1.
int mtl_recorder_shared_gated_ffn(void *rec, void *x, void *gate, size_t gateOffset, void *up, size_t upOffset,
                                  void *down, size_t downOffset, void *residual, int rows, int width, int hidden, int tail,
                                  int gateType, int upType, int downType, int batchCache,
                                  void *cpuGate, void *cpuUp, void *event, uint64_t value);
// mtl_residency_new returns a set of buffers that stay wired between command
// buffers, or NULL if the system has none (before macOS 15).
void *mtl_residency_new(void);
void mtl_residency_add(void *set, void *buffer);
void mtl_residency_free(void *set);
int mtl_recorder_expert_routes(void *rec, void *logits, size_t logitsOffset, void *bias, const ExpertStreamBatch *batch,
                               int experts, int raw, int sigmoid, float scale, int barrierBefore);
int mtl_recorder_expert_pass(void *rec, void *input, const ExpertStreamBatch *batch, const ExpertStreamBank *bank);
int mtl_recorder_expert_sum(void *rec, void *residual, const ExpertStreamBatch *batch, int dim);
typedef enum { M2Prefill, M2Flash, M2Dense, M2LibraryCount } M2Library;
void mtl_set_m2_source(M2Library kind, const char *source, size_t length);
void mtl_set_low_k_decode_source(const char* source, size_t length);
void mtl_set_iq_grid_source(const char *source, size_t length);
void mtl_set_dense_projection_source(const char *source, size_t length);
void mtl_set_vision_rotary_source(const char *source, size_t length);
int mtl_record_vision_attention(void *rec, void *q, void *k, void *v, void *out,
                                int rows, int heads, float scale, int barrierBefore);
int mtl_record_vision_rotary(void *rec, void *q, void *k, void *angles,
                             int rows, int qheads, int kheads, int dim, int halfRotary);
void mtl_set_quant_expand_source(const char *source, size_t length);
void mtl_set_compact_kv_source(const char *source, size_t length);
int mtl_recorder_mha_f16_kv_sinks(void *rec, void *q, void *k, void *v, void *sinks, void *out,
                                   int sq, int sk, int heads, int kvHeads, int dk, int window,
                                   float scale, int barrierBefore);
int mtl_q8_kv_available(void);
int mtl_recorder_dense_batch_attn(void *rec, void *q, void *k, void *v, void *inv, void *kc, void *vc, void *out,
    const uint32_t *states, int rows, int maxKeys, int heads, int kvHeads, int dk, int rotaryDim,
    int qStride, int kStride, int vStride, int kOffset, int vOffset, int window, float posDiv, float scale, float rotaryGain, int interleaved, int tiledPrefill, int barrierBefore);
int mtl_paged_f16kv_available(void);
int mtl_recorder_paged_mla(void *rec, void *q, void *compressed, void *latent, void *weights, void *inv,
    void *queries, void *out, void *table, const uintptr_t *slabs, int count, const uint32_t *states,
    int rows, int keys, int stride, float posDiv, float scale);
int mtl_recorder_paged_batch_attn(void *rec, void *q, void *k, void *v, void *inv, void *out, void *table,
    const uintptr_t *slabs, int slabCount, const uint32_t *states, int rows, int outputRows, int maxKeys, int heads, int kvHeads,
    int dk, int rotaryDim, int qStride, int kvStride, int kOffset, int vOffset, int tableStride, int window,
    float posDiv, float scale, float rotaryGain, int interleaved, int tiledPrefill, int q8, int barrierBefore);

int mtl_recorder_rope_interleaved_qk(void *rec, void *q, void *k, void *inv, int rows, int heads,
    int kvHeads, int dk, int position, int qElemOff, int kElemOff, float posDiv, int barrierBefore);
int mtl_recorder_pack_q8_kv(void *rec, void *kSrc, void *vSrc, void *kDst, void *vDst,
                           int kOffset, int kStride, int vOffset, int vStride,
                           int dst, int dstStride, int rows, int width, int values, int barrierBefore);
int mtl_recorder_mha_q8_kv(void *rec, void *query, void *keys, void *vals, void *out,
                          int sq, int sk, int heads, int kvHeads, int dk, int values, float scale, int barrierBefore);

int mtl_can_reduce_prefill_rows(int rows, int tile, int k, int n, int qt);

// mtl_available returns 1 if a Metal device with MPS support exists.
int mtl_available(void);

// Returns an owned copy of the active MTLDevice name, or NULL if unavailable.
char* mtl_copy_device_name(void);

// mtl_memory_budget samples the active device and reports whether it has a working-set limit.
int mtl_memory_budget(uint64_t *limit, uint64_t *allocated, uint64_t *registryID);

// mtl_matmul_f32 computes C[M,N] = A[M,K]·B[K,N], all row-major float32.
// Returns 0 on success, nonzero on failure.
int mtl_matmul_f32(const float* A, const float* B, float* C, int M, int K, int N,
                   int transA, int transB);

// mtl_rmsnorm_f32 computes O = X/√(mean(X²)+eps)·G over the last axis (RMSNorm), with
// X/O row-major [rows,dim] float32 and G [dim]. One GPU thread per row. Returns 0 on
// success, nonzero on failure.
int mtl_rmsnorm_f32(const float* X, const float* G, float* O, int rows, int dim, float eps);

// mtl_rope_f32 applies rotary position embeddings to Q[seq,width] (width=heads·hd),
// row-major float32, using host-precomputed inverse frequencies inv[hd/2] and posDiv.
// Returns 0 on success, nonzero on failure.
int mtl_rope_f32(const float* Q, const float* inv, float* O,
                 int seq, int width, int heads, int hd, int half, int posOffset, float posDiv);

// mtl_rope_backward_f32 applies the RoPE BACKWARD (inverse rotation) to the upstream
// gradient G[seq,width] into O, same layout/params as mtl_rope_f32. Returns 0 / nonzero.
int mtl_rope_backward_f32(const float* G, const float* inv, float* O,
                          int seq, int width, int heads, int hd, int half, int posOffset, float posDiv);

// mtl_softmax_f32 computes a stable softmax over the last axis of X[rows,dim] (row-major
// float32) into O. Returns 0 on success, nonzero on failure.
int mtl_softmax_f32(const float* X, float* O, int rows, int dim);

// mtl_crossentropy_f32 (§T401): per-row cross-entropy loss L[b] = lse − z[target] (caller means
// over b). Basic case only (no label-smoothing/z-loss). Fixes a 20ms silent CPU fallback.
int mtl_crossentropy_f32(const float* Z, const float* T, float* L, int b, int c);

// mtl_embed_f32 (§T402): row gather O[m,d], O[i,:]=Table[Idx[i],:]. The last metal training fallback.
int mtl_embed_f32(const float* Table, const float* Idx, float* O, int n, int m, int d);

// mtl_crossentropy_backward_f32 computes the cross-entropy gradient DZ[b,c] from logits Z[b,c]
// and float targets T[b], with scalar upstream gv, label-smoothing eps and z-loss zl.
// Returns 0 on success, nonzero on failure.
int mtl_crossentropy_backward_f32(const float* Z, const float* T, float* DZ,
                                  int b, int c, float gv, float eps, float zl);

// mtl_embed_backward_f32 scatter-adds G[m,d] into DTable[n,d] by float indices Idx[m]:
// DTable[Idx[i],:] += G[i,:] (float atomics, DTable uploaded zero). Returns 0 / nonzero.
int mtl_embed_backward_f32(const float* Idx, const float* G, float* DTable, int n, int d, int m);

// mtl_layernorm_f32 computes O = (X−mean)/√(var+eps)·G + B over the last axis, X/O
// row-major [rows,dim] float32 and G/B [dim]. Returns 0 on success, nonzero on failure.
int mtl_layernorm_f32(const float* X, const float* G, const float* B, float* O,
                      int rows, int dim, float eps);

// mtl_rmsnorm_backward_f32 computes the RMSNorm gradient DX[rows,dim] and DGamma[dim] from
// X/Gamma/G (upstream). DGamma is accumulated with float atomics (uploaded zero). Returns
// 0 on success, nonzero on failure.
int mtl_rmsnorm_backward_f32(const float* X, const float* Gamma, const float* G,
                             float* DX, float* DGamma, int rows, int dim, float eps);

// mtl_layernorm_backward_f32 computes the LayerNorm gradient DX[rows,dim], DGamma[dim] and
// DBeta[dim] from X/Gamma/G (upstream). DGamma/DBeta are float-atomic accumulators (uploaded
// zero). Returns 0 on success, nonzero on failure.
int mtl_layernorm_backward_f32(const float* X, const float* Gamma, const float* G,
                               float* DX, float* DGamma, float* DBeta, int rows, int dim, float eps);

// mtl_unary_f32 applies a unary elementwise op (selector `op`) to the n float32 elements
// of X into O. Returns 0 on success, nonzero on failure.
int mtl_unary_f32(const float* X, float* O, int n, int op);

// mtl_binary_f32 applies a same-shape binary elementwise op (selector `op`) to the n
// float32 elements of A and B into O. Returns 0 on success, nonzero on failure.
int mtl_binary_f32(const float* A, const float* B, float* O, int n, int op);

// mtl_addbias_f32 computes O[i,j] = X[rows,n][i,j] + B[n][j] (bias broadcast over rows).
// Returns 0 on success, nonzero on failure.
int mtl_addbias_f32(const float* X, const float* B, float* O, int rows, int n);

// mtl_gelu_backward_f32 computes DX[i] = G[i]·gelu'(X[i]) over n float32 elements.
// Returns 0 on success, nonzero on failure.
int mtl_gelu_backward_f32(const float* X, const float* G, float* DX, int n);

// mtl_silu_backward_f32 computes DX[i] = G[i]·silu'(X[i]) over n float32 elements.
// Returns 0 on success, nonzero on failure.
int mtl_silu_backward_f32(const float* X, const float* G, float* DX, int n);

// mtl_addbias_backward_f32 computes DB[j] = Σ_i G[rows,n][i,j] (column sum).
// Returns 0 on success, nonzero on failure.
int mtl_addbias_backward_f32(const float* G, float* DB, int rows, int n);

// mtl_qmatmul_q8_0 computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q8_0-quantized
// [N,K] weight (row-major, K/32 blocks per row of [f16 scale + 32 int8], §R94) — a
// quantized linear layer run on the GPU with the weights dequantized IN-KERNEL (no full-
// precision weight matrix materialized). One thread per output (mi,ni) streams the row's
// blocks; accumulation is f32 (vs the reference's f64, so V-CROSS uses a crossTol). K must
// be a multiple of 32. Returns 0 on success, nonzero on failure.
int mtl_qmatmul_q8_0(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_retention_f32 computes the RetNet retention forward O[L,dv] = (QKᵀ ⊙ D)·V for a single head,
// D_nm=γ^(n−m) (n≥m else 0), Q,K [L,dk], V,O [L,dv] (value expansion dv≠dk supported, §T178). One
// thread per query row streams keys with an incremental γ-decay and a register acc[dv] (dv must be
// ≤128) — no [L,L] score matrix. f32; 0 on success.
int mtl_retention_f32(const float* Q, const float* K, const float* V, float* O, int L, int dk, int dv, float gamma);

// mtl_retention_backward_f32 is the retention backward (§T174/§T191): (Q,K [L,dk], V,dO [L,dv]) →
// (dQ,dK [L,dk], dV [L,dv]). Value expansion dv≠dk supported. One thread per query row writes its own
// dQ row and atomically accumulates into the shared dK/dV (pre-zeroed). dk ≤ 128. 0 on success.
int mtl_retention_backward_f32(const float* Q, const float* K, const float* V, const float* dO,
                               float* dQ, float* dK, float* dV, int L, int dk, int dv, float gamma);

// mtl_qmatmul_q4_0 computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q4_0-quantized [N,K]
// weight (row-major, K/32 blocks per row of [f16 scale + 16 bytes of 32 4-bit nibbles], 18 B/
// block, §R94): low nibble → element i, high nibble → element i+16, value = d·(nibble−8). One
// thread per output (mi,ni) streams the row's blocks, dequantizing IN-KERNEL; f32 accumulation
// (V-CROSS crossTol vs the f64 reference). K must be a multiple of 32. 0 on success.
int mtl_qmatmul_q4_0(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_q4_1 computes O[M,N] = X[M,K] · dequant(W)ᵀ where each Q4_1 block stores
// little-endian f16 d, little-endian f16 m, and 16 split-half nibble bytes. Values reconstruct
// as d*q+m for q in [0,15]. K must be a multiple of 32. Returns 0 on success.
int mtl_qmatmul_q4_1(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_iq4_nl computes O[M,N] = X[M,K] · dequant(W)ᵀ where each type-20 block stores
// little-endian f16 d and 16 split-half nibble bytes indexing ggml's fixed nonlinear codebook.
// K must be a multiple of 32. Returns 0 on success.
int mtl_qmatmul_iq4_nl(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_iq4_xs computes O[M,N] = X[M,K] · dequant(W)ᵀ where each type-23
// 256-element super-block stores f16 d, eight signed 6-bit sub-scales, and 128
// split-half nonlinear-codebook nibbles. K must be a multiple of 256.
int mtl_qmatmul_iq4_xs(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_iq2_grid_upload copies one exact reconstructed IQ2 codebook into a process-lifetime
// immutable Metal buffer. qtype 16 expects 256x8 floats; qtype 17 expects 512x8 floats.
int mtl_iq2_grid_upload(int qtype, const float* grid, int count);

// mtl_iq2_s_grid_upload copies the exact 1024x8 IQ2_S codebook into one
// process-lifetime Metal buffer, packed as one uint16 per eight-value row.
int mtl_iq2_s_grid_upload(const unsigned short* grid, int count);

// Native exact-grid IQ2 matmuls over GGUF type-16 (66-byte IQ2_XXS blocks), type-17
// (74-byte IQ2_XS blocks), and type-22 (82-byte IQ2_S blocks). K must be a
// positive multiple of 256.
int mtl_qmatmul_iq2_xxs(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_qmatmul_iq2_xs(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_qmatmul_iq2_s(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// Native ternary matmuls over GGUF type-34 (54-byte TQ1_0 blocks) and type-35
// (66-byte TQ2_0 blocks). Both use 256-element blocks with a trailing f16 scale.
int mtl_qmatmul_tq1_0(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_qmatmul_tq2_0(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// Native compact-quant matmuls over GGUF type-39 MXFP4 (17 bytes/32 values)
// and type-41 Q1_0 (18 bytes/128 values).
int mtl_qmatmul_mxfp4(const float* X, const unsigned char* W, float* O, int M, int K, int N);
void mtl_set_nvfp4_source(const char *source, size_t length);
int mtl_qmatmul_nvfp4(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_recorder_situ_experts(void *rec, void *xh, void *logitsH, void *dstH,
    void *gateUpH, size_t gateUpOffset, void *downH, size_t downOffset, void *expertsH,
    int rows, int width, int hidden, int experts, int topK, int gateType, int downType, float scale, float beta, float linearBeta,
    int barrierBefore);
int mtl_qmatmul_q1_0(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_iq1_grid_upload copies the shared exact 2048x8 ternary codebook into one
// process-lifetime Metal buffer, packed as one uint16 per eight-value grid row.
int mtl_iq1_grid_upload(const unsigned short* grid, int count);

// Native exact-grid IQ1 matmuls over GGUF type-19 (50-byte IQ1_S blocks) and
// type-29 (56-byte IQ1_M blocks). K must be a positive multiple of 256.
int mtl_qmatmul_iq1_s(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_qmatmul_iq1_m(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_iq3_grid_upload copies one exact reconstructed IQ3 codebook into a process-lifetime
// immutable Metal buffer. qtype 18 expects 256x4 floats; qtype 21 expects 512x4 floats.
int mtl_iq3_grid_upload(int qtype, const float* grid, int count);

// Native exact-grid IQ3 matmuls over GGUF type-18 (98-byte IQ3_XXS blocks) and type-21
// (110-byte IQ3_S blocks). K must be a positive multiple of 256.
int mtl_qmatmul_iq3_xxs(const float* X, const unsigned char* W, float* O, int M, int K, int N);
int mtl_qmatmul_iq3_s(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_q4k computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q4_K-quantized [N,K]
// weight (row-major, K/256 super-blocks per row of 144 bytes, §R100) — the DOMINANT real-world
// quant (the bulk of Q4_K_M models), dequantized IN-KERNEL: asymmetric affine
// y = d·sc6·nibble − dmin·min6 with the 6-bit scale/min unpacked per get_scale_min_k4. One
// thread per output. K must be a multiple of 256. Returns 0 on success, nonzero on failure.
int mtl_qmatmul_q4k(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// Selects the simdgroup-cooperative Q4_K kernel (on, default) or the historical
// one-thread-per-output kernel (off) for same-process forced-off A/B measurement.
// Returns the previous setting. Unsupported devices transparently retain scalar.
int mtl_q2k_cooperative_set(int on);
int mtl_q2k_word_load_set(int on);
int mtl_q2k_word_load_active(int m, int k, int n);
void mtl_set_coop_max_m(int m);
int mtl_q4_0_cooperative_set(int on);
int mtl_q4_1_cooperative_set(int on);
int mtl_iq4_nl_cooperative_set(int on);
int mtl_iq4_xs_cooperative_set(int on);
int mtl_iq2_xxs_cooperative_set(int on);
int mtl_iq2_xs_cooperative_set(int on);
int mtl_iq2_s_cooperative_set(int on);
int mtl_tq1_cooperative_set(int on);
int mtl_tq2_cooperative_set(int on);
int mtl_mxfp4_cooperative_set(int on);
int mtl_q1_cooperative_set(int on);
int mtl_iq1_s_cooperative_set(int on);
int mtl_iq1_m_cooperative_set(int on);
int mtl_iq3_xxs_cooperative_set(int on);
int mtl_iq3_s_cooperative_set(int on);
int mtl_q8_0_cooperative_set(int on);
int mtl_q3k_cooperative_set(int on);
int mtl_q4k_cooperative_set(int on);
int mtl_q5k_cooperative_set(int on);
int mtl_q5k_wide_load_set(int on);
int mtl_q5k_wide_load_active(int m, int k, int n);

// mtl_qmatmul_q6k computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q6_K-quantized [N,K]
// weight (row-major, K/256 super-blocks per row of 210 bytes, §R99) — the higher-precision
// tensors of Q4_K_M models (attn_v/ffn_down/output), dequantized IN-KERNEL: SYMMETRIC
// y = d·scale·(q6−32) with a signed int8 sub-block scale and the 6-bit quant assembled from
// ql (low/high nibble) + qh (2 high bits). One thread per output. K must be a multiple of 256.
// Returns 0 on success, nonzero on failure.
int mtl_qmatmul_q6k(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// Selects the SIMD-group-cooperative Q6_K M=1 kernel (on, default) or the
// historical scalar-K kernel (off) for same-process forced-off measurement.
// Returns the previous setting. Unsupported devices transparently retain scalar.
int mtl_q6k_cooperative_set(int on);

// mtl_qmatmul_q5k computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q5_K-quantized [N,K]
// weight (row-major, K/256 super-blocks per row of 176 bytes, §R102) — the Q5_K_M weight
// format, dequantized IN-KERNEL: Q4_K's asymmetric affine y = d·sc6·q5 − dmin·min6 plus a 5th
// bit per quant from the qh plane (q5 = nibble | highbit<<4). One thread per output. K must be a
// multiple of 256. Returns 0 on success, nonzero on failure.
int mtl_qmatmul_q5k(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_q2k computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q2_K-quantized [N,K]
// weight (row-major, K/256 super-blocks per row of 84 bytes, §R104) — the smallest quant (Q2_K,
// for very large models), dequantized IN-KERNEL: asymmetric affine y = d·(sc&0xF)·q2 −
// dmin·(sc>>4) with q2 ∈ [0,3] 2-bit and plain 4-bit nibble scale/min (no get_scale_min_k4, no
// hmask). One thread per output. K must be a multiple of 256. Returns 0 on success, nonzero on
// failure.
int mtl_qmatmul_q2k(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qmatmul_q3k computes O[M,N] = X[M,K] · dequant(W)ᵀ where W is a Q3_K-quantized [N,K]
// weight (row-major, K/256 super-blocks per row of 110 bytes, d LAST, §R103) — dequantized
// IN-KERNEL: SYMMETRIC y = d·(sc6−32)·(q3−4) with a signed 6-bit sub-block scale (from the
// aux/kmask splice) and the 3-bit quant assembled from qs (2 low bits) + hmask (1 high bit,
// INVERTED). One thread per output. K must be a multiple of 256. Returns 0 on success.
int mtl_qmatmul_q3k(const float* X, const unsigned char* W, float* O, int M, int K, int N);

// mtl_qweight_upload copies a quantized weight blob into a DEVICE-RESIDENT MTLBuffer (retained
// beyond the call) and returns an opaque handle, so the weight is uploaded ONCE and reused across
// many matmuls — the decode loop, which reuses every weight for every token, is where this pays
// off (§T153). Returns NULL on failure. Free with mtl_qweight_free.
void* mtl_qweight_upload(const unsigned char* W, int len);
// Allocate retained shared weight storage for a caller that fills it directly.
void *mtl_shared_weight_new(size_t bytes, void **contents);

// mtl_qweight_free releases a buffer returned by mtl_qweight_upload.
void mtl_qweight_free(void* handle);

// Device-resident tensor primitive (ADR-0019 Phase 1, §T367): upload/download/free a
// general host-visible device buffer. mtl_devbuf_upload retains a Shared MTLBuffer of
// nbytes and returns its handle (NULL on failure); mtl_devbuf_download copies nbytes
// back to dst (0 ok, <0 error); mtl_devbuf_free releases the handle.
int mtl_batch_dispatch_bench(int iters, int oneBuffer);
int mtl_chain_matmul_relu(const float* A, const float* B, float* Out, int M, int K, int N);
int mtl_touch_buffers(void *const *buffers, int count);
void mtl_with_decode_resource_scope(uintptr_t handle);
void* mtl_recorder_begin(void);
// mtl_recorder_begin_concurrent opens a production recorder whose custom kernels share one
// MTLDispatchTypeConcurrent compute encoder. Recorder operations accept a barrier-before bit;
// blit/MPS/submission boundaries close the encoder automatically.
void* mtl_recorder_begin_concurrent(void);
// mtl_recorder_begin_profile opens an opt-in recorder that samples GPU timestamps at the
// boundaries of at most maxEvents explicit compute/blit encoders. The default recorder stays
// allocation- and sampling-free. Profiling requires Apple stage-boundary timestamp counters.
int mtl_recorder_profile_support(void);
void* mtl_recorder_begin_profile(int maxEvents);
#define MTL_RECORDER_PROFILE_LABEL_CAPACITY 96
typedef struct {
    char label[MTL_RECORDER_PROFILE_LABEL_CAPACITY];
    unsigned long long startOffsetNS;
    unsigned long long ticks;
    unsigned long long durationNS;
} mtl_recorder_profile_event_snapshot;
// The event array and label tokens belong to the recorder until Free.
typedef struct {
    mtl_recorder_profile_event_snapshot* events;
    uintptr_t* labelTokens;
    int eventCount;
    int omittedMPS;
    int omittedOverflow;
    int omittedUnsupported;
    unsigned long long timestampFrequency;
    uint64_t hostCommit, gpuStart, gpuEnd, hostWaitEnd;
    int status;
} mtl_recorder_profile_snapshot_view;
mtl_recorder_profile_snapshot_view mtl_recorder_profile_view(void* rec);
int mtl_recorder_unary(void* rec, void* xh, void* oh, int n, int op, int barrierBefore);
int mtl_recorder_bias_gelu(void* rec, void* xh, void* bh, void* oh,
                           int rows, int n, int approximate, int barrierBefore);
int mtl_recorder_swiglu_halves(void *rec, void *gu, void *out, int rows, int hidden, int barrierBefore);
int mtl_recorder_masked_f32_projection(void *rec, void *input, void *weights, size_t weightOffset,
                            void *mask, void *out, int rows, int inputs, int outputs, int barrierBefore);
int mtl_recorder_binary(void* rec, void* ah, void* bh, void* oh, int n, int op, int barrierBefore);
int mtl_recorder_blit(void* rec, void* srcH, size_t srcOff, void* dstH, size_t dstOff, size_t nbytes);
int mtl_recorder_copy2d(void* rec, void* srcH, int srcOff, int srcStride,
                        void* dstH, int dstOff, int dstStride, int rows, int rowFloats);
int mtl_recorder_f32_to_f16_2d(void* rec, void* srcH, int srcOff, int srcStride,
                               void* dstH, int dstOff, int dstStride, int rows, int rowFloats);
int mtl_recorder_f32_to_f16_kv_2d(void* rec,
                                  void* kSrcH, int kSrcOff, int kSrcStride,
                                  void* vSrcH, int vSrcOff, int vSrcStride,
                                  void* kDstH, int kDstOff, int kDstStride,
                                  void* vDstH, int vDstOff, int vDstStride,
                                  int rows, int rowFloats, int barrierBefore);
int mtl_rope_f16kv_append_set(int on);
int mtl_recorder_rope_f16kv_append(void* rec,
                                   void* qh, void* kh, void* vh, void* invh,
                                   void* kCacheH, void* vCacheH,
                                   int headsQ, int headsK, int hd, int half,
                                   int pos, int cacheOff, float posDiv, int interleaved, int barrierBefore);
int mtl_recorder_rope_pair_f16kv_append(void* rec,
                                        void* qkvh, void* invh, void* kCacheH, void* vCacheH,
                                        int stride, int headsQ, int offQ, int headsK, int offK,
                                        int hd, int half, int vOff, int vDim,
                                        int pos, int cacheOff, float posDiv, int barrierBefore);
int mtl_recorder_matmul(void* rec, void* ah, void* bh, void* ch, int M, int K, int N,
                        int bStride, int bOffset, int accumulate);
void mtl_host_gated_delta_step(void *state, void *next, const float *q, const float *k,
                               const float *v, const float *decay, const float *beta,
                               float *out, int key_heads, int value_heads, int groups);
void mtl_host_gated_delta_pair(void *first, void *second, const float *query, const float *key,
                               const float *value, const float *decay, const float *beta,
                               float *out, int key_heads, int value_heads, int groups);
int mtl_gated_delta_available(const char *source, size_t sourceLen);
int mtl_recorder_greedy_token(void *rec, const char *source, size_t length, void *logits,
                              void *tokens, int slot, int width, int barrierBefore);
int mtl_recorder_gather_token(void *rec, const char *source, size_t length, void *table, size_t offset, int format,
                              void *tokens, int slot, void *out, int width, float scale, int barrierBefore);
typedef struct {
    void *weights;         // Q6_K projection
    size_t offset;
    void *plane;           // codes, then scales and units at these offsets
    size_t scales, units;
    uint32_t vocab, blocks;
    float step, margin;
} HeadScreen;
int mtl_recorder_greedy_logits(void *rec, const char *source, size_t length, const HeadScreen *head,
                               void *x, void *logits, int rows, int barrierBefore);
int mtl_recorder_gated_delta_history(void *rec, const char *source, size_t sourceLen,
                                    void *qkv, void *history, const uint32_t *spans, int count,
                                    int keep, int width, int stride, int barrierBefore);
int mtl_recorder_gated_delta_prepare(void *rec, const char *source, size_t sourceLen, void **buffers,
                                    int start, int tokens, int keyHeads, int valueHeads, int taps, int qkvStride, size_t historyOffset, const uint32_t *states, int spanCount, int barrierBefore);
int mtl_recorder_gated_delta_output(void *rec, const char *source, size_t sourceLen,
                                   void *input, void *gate, void *gain, void *out,
                                   int tokens, int heads, int gateStride, int gateOffset, float eps, int silu, int barrierBefore);
int mtl_recorder_gated_delta(void *rec, const char *source, size_t sourceLen,
                             void *q, void *k, void *v, void *decay, void *beta,
                             void *parent, void *first, void *next, void *out,
                             int start, int tokens, int keyHeads, int valueHeads, size_t stateOffset, const uint32_t *states, int spanCount, int reset, int barrierBefore);
int mtl_recorder_grouped_rmsnorm(void *rec, void *x, void *gain, void *out,
    int rows, int dim, int groups, float eps, int barrierBefore);
int mtl_recorder_qk_head_norm(void *rec, void *qg, void *q, void *k, void *qGain, void *kGain, int seq,
                              int strideQ, int strideK, int offsetK, int headsQ, int headsK, int dim, float qEps, float kEps,
                              int barrierBefore);
int mtl_recorder_rmsnorm_q8_project(void *rec, void *x, void *gain, void *weights, size_t offset,
                                    void *normalized, void *out, int inputs, int outputs, float eps, int barrierBefore);
int mtl_record_packed_router(void *rec, void *x, void *weights, void *out, int barrierBefore);
int mtl_recorder_rmsnorm_f32_matvec(void *rec, void *x, void *gain, void *weights,
                                    void *normalized, void *out, int k, int n, float eps, int barrierBefore);

int mtl_encoder_norm_available(void);
void mtl_set_encoder_norm_source(const char *source, size_t length);
int mtl_recorder_head_norm_rope(void *rec, void *q, void *k, void *qGain, void *kGain, void *inv,
                                 int rows, int heads, int kvHeads, int dim, float eps, int barrierBefore);
int mtl_recorder_sandwich_norm(void *rec, void *residual, void *update, void *post, void *pre, void *out,
                                int rows, int dim, float eps, int barrierBefore);
int mtl_recorder_residual_rmsnorm(void *rec, void *residual, void *update, void *gain, void *out,
                                   int rows, int dim, float eps, int barrierBefore);
int mtl_recorder_rmsnorm(void* rec, void* xh, void* gh, void* oh, int rows, int dim, int stride, float eps, int barrierBefore);
int mtl_recorder_layernorm(void* rec, void* xh, void* gh, void* bh, void* oh, int rows, int dim, float eps);
int mtl_recorder_addbias(void* rec, void* xh, void* bh, void* oh, int rows, int n, int barrierBefore);
int mtl_recorder_prepare_mla_latents(void *rec, void *q, void *compressed, void *latent, void *weights, void *inv,
    void *queries, void *cache, int rows, int heads, int nope, int rope, int rank, int pos, float posDiv, int halfCache, int barrierBefore);
int mtl_recorder_project_mla_latents(void *rec, void *latent, void *weights, void *out,
    int rows, int heads, int rank, int width, int barrierBefore);
int mtl_recorder_prepare_mla_cache(void *rec, void *q, void *compressed, void *kv, void *inv, void *kCache, void *vCache,
    int rows, int heads, int nope, int rope, int value, int rank, int pos, float posDiv, int halfCache, int barrierBefore);
int mtl_recorder_rope(void* rec, void* qh, void* invh, void* oh,
                      int seq, int width, int heads, int hd, int half, int posOffset, float posDiv,
                      int elemOff, int barrierBefore);
int mtl_recorder_rope2(void* rec, void* qh, void* kh, void* invh,
                       int seq, int qStride, int kStride, int headsQ, int offQ, int headsK, int offK,
                       int hd, int half, int posOffset, float posDiv, float gain, int barrierBefore);
int mtl_recorder_rope2_split(void* rec, void* qkvh, void* invh,
                             void* qh, void* kh, void* vh,
                             int seq, int stride, int headsQ, int offQ, int headsK, int offK,
                             int hd, int half, int vOff, int vDim, int posOffset, float posDiv,
                             void* kCache, void* vCache, int cacheOff, int barrierBefore);
int mtl_recorder_flashattn(void* rec, void* qh, void* kh, void* vh, void* oh,
                           int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale);
enum { MTLMLAShortKeyMin = 8193, MTLMLAFullKeyMin = 34816, MTLMLAFullKeyMax = 65536 };
int mtl_mla_full_key_products(int rows, int keys);
int mtl_mla_stream_prefill(void *rec, void *q, void *compressed, void *latent, void *wk, void *wv,
                           void *inv, void *cache, void *queries, void *out, int rows, int pos, float divisor, float scale);
int mtl_recorder_mha_rect(void *rec, void *q, void *k, void *v, void *out, void *workspace,
    int sq, int sk, int heads, int kvHeads, int dqk, int dv, int valueStride, int causal, int window, int symmetric, float scale, int halfKV, int fastCached, int barrierBefore);
int mtl_recorder_mha(void* rec, void* qh, void* kh, void* vh, void* oh,
                     int sq, int sk, int dm, int heads, int kvHeads, int dk,
                     int causal, int window, float scale, int qElemOff, int kvElemOff, int outElemOff, int barrierBefore);
int mtl_recorder_mha_f16kv(void* rec, void* qh, void* kh, void* vh, void* oh,
                           int sq, int sk, int dm, int heads, int kvHeads, int dk,
                           int causal, int window, float scale, int qElemOff, int kvElemOff, int oElemOff, int barrierBefore, int fastCached);
int mtl_recorder_finish(void* rec);
int mtl_recorder_commit(void* rec);
int mtl_recorder_wait(void* rec);
double mtl_last_gpu_seconds(void);

// mtl_probe_gemm_dtype times an MPS GEMM [M,K]x[K,N] in f16 (f16!=0) or f32 and returns the best
// per-GEMM GPU seconds over its own private buffers. <0 on failure.
double mtl_probe_gemm_dtype(int M, int K, int N, int f16, int reps);

// Pure streaming read over `bytes`, same threadgroup shape as the cooperative quantized matmul.
double mtl_probe_read_bw(double bytes, int reps);

// Hand-written tiled simdgroup GEMM, for pricing a replacement of MPS.
double mtl_probe_sg_gemm(int M, int K, int N, int reps);
int mtl_check_sg_gemm(const float* A, const float* B, float* C, int M, int K, int N);

// MPS GEMM timed with rotating weight buffers so none stays cache-resident.
double mtl_probe_gemm_cold(int M, int K, int N, int f16, int nbuf);

// Per-dispatch vs per-encoder overhead: n trivial dispatches packed `per` to a compute encoder.
double mtl_probe_encoder_cost(int n, int per, int reps);

// maxTotalThreadsPerThreadgroup for the decode attention pipelines (register-pressure proxy).
int mtl_probe_pipeline_occupancy(int* out);

// f16 short-prompt weight path (Q4_K only). On by default, gated to M <= max_m.
void mtl_set_q4k_dq_gemm_f16(int on);
void mtl_set_q4k_dq_gemm_f16_max_m(int m);

// Persistent expanded-weight cache. max_gb <= 0 disables (default). Holds each Q4_K weight's f16
// expansion so prefill stops paying for it every pass, at the cost of ~3x the model file in memory.
void mtl_set_f16_min_n(int n);
void mtl_set_splitk_decode(int on);
void mtl_set_splitk_chunks(int n);
void mtl_set_splitk_perchunk(int n);
void mtl_set_splitk_half(int on);
void mtl_set_splitk_quad(int on);
void mtl_set_splitk_fused(int on);
double mtl_set_weight_cache(double max_gb);
void mtl_weight_cache_stats(int* hits, int* misses, double* bytes, double* limit);
void mtl_set_q4k_mm(int on);
int mtl_recorder_dequant_qk(void* rec, void* wbuf, size_t weightOffset, void* oh, int K, int N, int qt);
void mtl_set_q4k_dq_gemm(int on);
void mtl_set_flash_mm(int on);
int mtl_probe_mixed_mma(void);
int mtl_recorder_flash_mm(void* rec, void* qh, void* kh, void* vh, void* oh, int sq, int sk, int dm, int heads, int kvHeads, int causal, float scale);
void mtl_recorder_free(void* rec);
void* mtl_devbuf_upload(const void* data, int nbytes);
void* mtl_devbuf_alloc_zero(int nbytes);
int mtl_devbuf_download(void* handle, void* dst, int nbytes);
int mtl_devbuf_upload_into(void* handle, const void* src, int nbytes);
int mtl_devbuf_greedy_index(void* handle, int n);
int mtl_devbuf_greedy_rows(void* handle, int width, int rows, int* indices);
int mtl_devbuf_masked_greedy_rows(void* handle, const uint32_t* masks, int width, int rows, int* indices);
int mtl_devbuf_masked_logprobs(void* handle, const uint32_t* masks, const int32_t* counts, int width, int rows, int capacity, int32_t* indices, float* scores);
typedef struct {
    float inv_temperature, top_p, uniform;
    uint32_t row, top_k;
    float min_p, radius;
    uint32_t adjusted;
    float draw_inv_temperature; // the draw's 1/T; inv_temperature sets the filters'
} mtl_sample_draw;

typedef struct {
    int32_t token;
    float logit, peak;
    uint32_t padding;
    uint64_t weight_total, cutoff_before, cutoff_through, draw_before, draw_through, kept;
    float min_p_discarded, min_p_kept;
    float k_boundary, p_boundary;
    uint32_t near_k, near_p;
} mtl_sample_result;

int mtl_devbuf_sample_masked_rows(void *handle, const char *source, size_t source_length,
                              const uint32_t *masks, int width, int rows,
                              const mtl_sample_draw *params, int draws, mtl_sample_result *output,
                                 const uint32_t *positions, const float *patches, int patch_count);
int mtl_devbuf_gather_f32(void *handle, const char *source, size_t source_length,
                          const uint32_t *positions, int count, float *scores);
int mtl_devbuf_download_range(void *handle, void *dst, size_t offset, size_t length);
int mtl_devbuf_upload_range(void *handle, const void *src, size_t offset, size_t length);
// Select k pairs per row in descending score and ascending token-ID order.
int mtl_devbuf_topk_rows(void *handle, int first, int width, int rows, int k, const int *greedy, int *out_idx, float *out_val);
const float *mtl_devbuf_sampling_data(void* handle, int n);
int mtl_devbuf_adjusted_topk(void* handle, int row, int n, int k, const int* counts, const uint32_t* bias_ids, const float* bias, int bias_count, double repetition, double frequency, double presence, int* out_idx, double* out_val);
int mtl_devbuf_minp(void* handle, int n, int capacity, double inv_temperature, double min_p, int* indices, float* values);
enum {
    MTL_NUCLEUS_HEAD_DEPTH = 8,
    MTL_NUCLEUS_TAIL_DEPTH = 32,
    MTL_NUCLEUS_BINS_PER_LOGIT = 16,
    MTL_NUCLEUS_TAIL_BINS = (MTL_NUCLEUS_TAIL_DEPTH - MTL_NUCLEUS_HEAD_DEPTH) * MTL_NUCLEUS_BINS_PER_LOGIT + 1
};
int mtl_devbuf_nucleus_prefix(void* handle, int n, int capacity, double inv_temperature, double peak,
                             int* indices, float* values, int* tail, int tail_bins);

void mtl_devbuf_free(void* handle);

// mtl_qmatmul_resident is a quantized matmul whose weight is the already-resident buffer `wbuf`
// (from mtl_qweight_upload) instead of per-call bytes — only X is uploaded each call. qtype is the
// ggml code, including 39=MXFP4 and 41=Q1_0; it selects the matching cached pipeline (§T155).
// Returns 0 on success, -7 for an unknown qtype, nonzero otherwise.
int mtl_qmatmul_resident(const float* X, void* wbuf, size_t weightOffset, float* O, int M, int K, int N, int qtype, int mapped);

typedef struct {
    void *weight;
    size_t offset;
    int rows;
    int qtype;
} mtl_projection;
int mtl_qmatmul_resident_group(const float *x, float *out, int m, int k, const mtl_projection *projections, int count);

int mtl_supports_packed_swiglu(void);
int mtl_recorder_gated_ffn(void *rec, void *x, void *gu, void *down, void *residual,
                           int rows, int width, int hidden, int gateType, int downType, int barrierBefore);
int mtl_recorder_mapped_gated_ffn(void *rec, void *x, void *gate, size_t gateOffset, void *up, size_t upOffset,
                                  void *down, size_t downOffset, void *residual, int rows, int width, int hidden,
                                  int gateType, int upType, int downType, int batchCache);

// mtl_recorder_qmatmul (§T413): record-mode quantized matmul over a DeviceBuffer X/O and a resident
// quantized weight — the quantized batched-decode building block. Same qtype codes as above.
enum { MTLProjectionScratch, MTLProjectionCache, MTLProjectionBatchCache, MTLProjectionRowCache };
int mtl_recorder_qmatmul(void* rec, void* xh, void* wbuf, size_t weightOffset, void* oh, int M, int K, int N, int qtype, int barrierBefore, int cacheWeights, int allowHalf, int groupedPrefill);
enum {
    MTLPairedQKMaxNarrowOutputs = 1024,
    MTLPairedQKDownInputs = 12288,
    MTLPairedQKDownOutputs = 4096,
};
int mtl_recorder_qmatmul_acc(void* rec, void* xh, void* wbuf, size_t weightOffset, void* oh, int M, int K, int N, int qtype, int barrierBefore);

// Heterogeneous QKV prefill group: q/k/v retain their original resident quantized buffers and
// types. The caller passes needsFill=1 until the command that prepares the combined f16
// expansion completes. allowDirect enables raw M2 projection after the first short MPS batch.
void* mtl_qgroup_alloc(int nbytes);
void mtl_qgroup_free(void* handle);
int mtl_qgroup_download(void* handle, void* dst, int nbytes);
int mtl_prepare_short_mixed_qkv(void);
int mtl_recorder_mapped_qkv_append(void *rec, void *x,
    void *wq, size_t offQ, void *wk, size_t offK, void *wv, size_t offV,
    void *query, void *inv, void *keys, void *values, int k, int qw, int kvw, int dk,
    int qt, int kt, int vt, int pos, int cacheOff, float posDiv, int barrierBefore);
int mtl_prepare_mixed_qkv_decode(void);
int mtl_recorder_qmatmul_mixed3(void* rec, void* xh,
                               void* w0, size_t off0, int n0, int qt0,
                               void* w1, size_t off1, int n1, int qt1,
                               void* w2, size_t off2, int n2, int qt2,
                               void* expanded, void* oh, int M, int K, int needsFill, int allowDirect, int barrierBefore);

// mtl_mha_f32 computes fused multi-head scaled-dot-product attention (forward):
// Q[sq,dm], K[sk,dkv], V[sk,dkv] → O[sq,dm], dkv = kvHeads*dk, dk = dm/heads.
// Per query head h (sharing KV head h/(heads/kvHeads) for GQA): scores =
// scale·Qₕ·Kₕᵀ, causal −∞ mask for key > query abs-pos when causal!=0, softmax,
// ·Vₕ. A positive window restricts each query to the window most recent keys
// (sliding-window attention); 0 = full attention. Requires dk ≤ 128. Returns 0 on
// success, nonzero on failure.
int mtl_mha_f32(const float* Q, const float* K, const float* V, float* O,
                int sq, int sk, int dm, int heads, int kvHeads, int dk,
                int causal, int window, float scale);

// mtl_flashattn_f32 is FlashAttention-2 forward (Dao 2023): exact multi-head
// scaled-dot-product attention over Q[seq,dm], K,V[seq,kvHeads*dk] (sq==sk; query head
// h shares K/V head h/(heads/kvHeads) for GQA/MQA), computed with the online-softmax
// tiling so no [seq,seq] score row is ever materialized — one thread per (head, query
// row) keeps only a running max m, normalizer ℓ and an O(dk) output accumulator,
// streaming the keys once. causal!=0 masks keys past the query row. Requires dk ≤ 128.
// Same result as mtl_mha_f32 up to float reassociation. Returns 0 on success, nonzero
// on failure.
int mtl_flashattn_f32(const float* Q, const float* K, const float* V, float* O,
                      int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale);

// mtl_mha_mps (§T394): attention forward via MPS(Q·Kᵀ)→causal softmax→MPS(P·V) — ~15× faster than
// the hand-written flash kernel (§T393). Q,O are [seq,dm]; K,V are [seq,kvHeads·dk].
int mtl_mha_mps(const float* Q, const float* K, const float* V, float* O,
                int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale);

// mtl_mha_mpsgraph: attention forward via a single cached MPSGraph
// (reshape→transpose→matmul QKᵀ→scale→+causal-mask→softmax→matmul PV→transpose back). All heads
// batched in ONE graph run (vs mtl_mha_mps's per-head serialized MPS loop). Q,O are [seq,dm];
// K,V are [seq,kvHeads·dk]. GQA via explicit KV broadcast.
int mtl_mha_mpsgraph(const float* Q, const float* K, const float* V, float* O,
                     int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale);

// Execute B independent, equally sized sequences in one cached MPSGraph.
// Q/O are [batch,seq,dm]; K/V are [batch,seq,kvHeads*dk].
int mtl_mha_mpsgraph_batched(const float* Q, const float* K, const float* V, float* O,
                             int batch, int seq, int dm, int heads, int dk,
                             int causal, int kvHeads, float scale);

// mtl_attn_cache_cap_set (§T622) sets the effective MPSGraph attention cache cap (clamped to
// [1,16]), clears all resident graphs, and returns the previous cap. cap==1 reproduces the old
// single last-shape cache (per-length recompile) for the variable-length prefill A/B. Test-only.
int mtl_attn_cache_cap_set(int cap);

// mtl_mha_decode_host (§T432): cooperative decode/prefill attention over host slices — the per-op
// path's route onto the §T428/431 kernel (the two-pass kernel is ~serial in sk at small sq).
int mtl_mha_decode_host(const float* Q, const float* K, const float* V, float* O,
                        int sq, int sk, int dm, int heads, int kvHeads, int dk,
                        int causal, float scale);

// mtl_mha_backward_mps (§T399/T400): attention backward via MPS matmuls (dV=Pᵀ·dO, dP=dO·Vᵀ,
// dQ=scale·dS·K, dK=scale·dSᵀ·Q) — the backward analog of mtl_mha_mps. Supports GQA (kvHeads<heads,
// dK/dV accumulate via MPS beta=1). window==0. Q/dQ/dO [seq,dm]; K/V/dK/dV [seq,kvHeads·dk].
int mtl_mha_backward_mps(const float* Q, const float* K, const float* V, const float* dO,
                         float* dQ, float* dK, float* dV,
                         int seq, int dm, int heads, int dk, int causal, int kvHeads, float scale);

// Execute the window-free backward of B independent, equally sized sequences in one cached
// MPSGraph. Q/dQ/dO are [batch,seq,dm]; K/V/dK/dV are [batch,seq,kvHeads*dk].
int mtl_mha_backward_mpsgraph_batched(const float* Q, const float* K, const float* V, const float* dO,
                                      float* dQ, float* dK, float* dV,
                                      int batch, int seq, int dm, int heads, int dk,
                                      int causal, int kvHeads, float scale);

int mtl_prenorm_ffn_f32(const float* X, const float* Gamma, const float* Beta,
                        const float* W1, const float* B1, const float* W2, const float* B2,
                        float* Y, int rows, int dim, int hidden, float eps);
int mtl_prenorm_ffn_backward_f32(const float* X, const float* Gamma, const float* Beta,
                                 const float* W1, const float* B1, const float* W2, const float* B2,
                                 const float* dO, float* dX, float* dGamma, float* dBeta,
                                 float* dW1, float* dB1, float* dW2, float* dB2,
                                 int rows, int dim, int hidden, float eps);

int mtl_prenorm_attention_f32(const float* X, const float* Gamma, const float* Beta,
                              const float* Wq, const float* Wk, const float* Wv, const float* Wo,
                              float* Y, int rows, int dim, int batch, int seq, int heads, float eps);
int mtl_prenorm_attention_backward_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo, const float* dO,
    float* dX, float* dGamma, float* dBeta, float* dWq, float* dWk, float* dWv, float* dWo,
    int rows, int dim, int batch, int seq, int heads, float eps);

int mtl_prenorm_transformer_block_f32(
    const float* X, const float* Gamma1, const float* Beta1,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo,
    const float* Gamma2, const float* Beta2,
    const float* W1, const float* B1, const float* W2, const float* B2,
    float* Y, int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2);
int mtl_prenorm_transformer_block_backward_f32(
    const float* X, const float* Gamma1, const float* Beta1,
    const float* Wq, const float* Wk, const float* Wv, const float* Wo,
    const float* Gamma2, const float* Beta2,
    const float* W1, const float* B1, const float* W2, const float* B2,
    const float* dO,
    float* dX, float* dGamma1, float* dBeta1,
    float* dWq, float* dWk, float* dWv, float* dWo,
    float* dGamma2, float* dBeta2,
    float* dW1, float* dB1, float* dW2, float* dB2,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2);

// Dynamic pointer tables keep the depth-2-through-8 stack ABI bounded. The
// bridge consumes every address synchronously and retains none of them.
int mtl_prenorm_transformer_stack_f32(
    const uintptr_t* inputs, uintptr_t output, int depth,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2);
int mtl_prenorm_transformer_stack_backward_f32(
    const uintptr_t* inputs, const uintptr_t* outputs, int depth,
    int rows, int dim, int hidden, int batch, int seq, int heads,
    float eps1, float eps2);

int mtl_layernorm_sequence_classifier_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* W, const float* Bias, float* Y,
    int rows, int dim, int classes, int batch, int seq, float eps);
int mtl_layernorm_sequence_classifier_backward_f32(
    const float* X, const float* Gamma, const float* Beta,
    const float* W, const float* Bias, const float* dY,
    float* dX, float* dGamma, float* dBeta, float* dW, float* dBias,
    int rows, int dim, int classes, int batch, int seq, float eps);

int mtl_patch_embed_sequence_f32(
    const float* Patches, const float* Class, const float* Pos,
    const float* W, const float* Bias, float* Y,
    int rows, int patchDim, int dim, int batch, int patches, int seq);
int mtl_patch_embed_sequence_backward_f32(
    const float* Patches, const float* Class, const float* Pos,
    const float* W, const float* Bias, const float* dY,
    float* dPatches, float* dClass, float* dPos, float* dW, float* dBias,
    int rows, int patchDim, int dim, int batch, int patches, int seq);

// Whole-objective ViT training boundary. inputs contains packed patches,
// targets, and parameters in ViT.Params order; outputs contains scalar loss
// followed by one gradient per parameter. All addresses are consumed
// synchronously and retained nowhere.
uintptr_t mtl_vit_inference_session_new(
    const uintptr_t* inputs, int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes, float eps1, float eps2, float finalEps, int* status);
int mtl_vit_inference_session_forward(uintptr_t handle, const float* patches, float* output);
void mtl_vit_inference_session_close(uintptr_t handle);

int mtl_vit_forward_f32(
    const uintptr_t* inputs, uintptr_t output,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps);

int mtl_vit_loss_and_grad_f32(
    const uintptr_t* inputs, const uintptr_t* outputs,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps);

// Stateful ViT F32 AdamW boundary. Construction uploads Params-order
// parameters once. Each step returns only the scalar loss; sync is the explicit
// host materialization point. The opaque handle must be released with close.
uintptr_t mtl_vit_adamw_session_new(
    const uintptr_t* params,
    int depth, int batch, int patches, int patchDim,
    int dim, int hidden, int heads, int classes,
    float eps1, float eps2, float finalEps,
    float lr, float beta1, float beta2, float adamEps, float weightDecay,
    int* status);
int mtl_vit_adamw_session_step(
    uintptr_t handle, const float* patches, const float* targets, float* loss);
int mtl_vit_adamw_session_sync(uintptr_t handle, const uintptr_t* params);
int mtl_vit_adamw_session_close(uintptr_t handle);

// Whole-objective causal GPT training boundary. inputs contains token indices,
// targets, and parameters in GPT.Params order; outputs contains scalar loss
// followed by one gradient per parameter. All addresses are consumed
// synchronously and retained nowhere.
int mtl_gpt_loss_and_grad_f32(
    const uintptr_t* inputs, const uintptr_t* outputs,
    int depth, int seq, int ctx, int vocab,
    int dim, int hidden, int heads,
    float eps1, float eps2, float finalEps);

// Stateful causal-GPT F32 AdamW boundary. Construction uploads Params-order
// parameters once. Each step returns only the scalar loss; sync is the explicit
// host materialization point. The opaque handle must be released with close.
uintptr_t mtl_gpt_adamw_session_new(
    const uintptr_t* params,
    int depth, int seq, int ctx, int vocab,
    int dim, int hidden, int heads,
    float eps1, float eps2, float finalEps,
    float lr, float beta1, float beta2, float adamEps, float weightDecay,
    int* status);
int mtl_gpt_adamw_session_step(
    uintptr_t handle, const float* tokenIndices, const float* targets, float* loss);
int mtl_gpt_adamw_session_sync(uintptr_t handle, const uintptr_t* params);
int mtl_gpt_adamw_session_close(uintptr_t handle);

// mtl_mha_backward_f32 is the SDPA backward: (Q,K,V,dO)[sq,·] → (dQ,dK,dV). One
// thread per (head, query row): dQ is written exclusively (own head slice + row),
// while dK/dV are accumulated with atomic float adds because query heads in a GQA
// group and all query rows share them. Requires dk ≤ 128 and float-atomic support;
// returns 0 on success, -5 if the GPU lacks the atomic pipeline (caller falls back
// to the reference), nonzero otherwise.
int mtl_mha_backward_f32(const float* Q, const float* K, const float* V, const float* dO,
                         float* dQ, float* dK, float* dV,
                         int sq, int sk, int dm, int heads, int kvHeads, int dk,
                         int causal, int window, float scale);

// mtl_conv2d_f32 is 2-D cross-correlation (forward conv): X[N,C,H,W] ⋆ W[F,C,KH,KW]
// (+ per-filter Bias[F]) → Out[N,F,ho,wo] with the given stride and zero-padding.
// One thread per output element (no accumulation races). B is a length-F buffer of
// zeros when the layer has no bias. Returns 0 on success, nonzero on failure.
int mtl_conv2d_f32(const float* X, const float* W, const float* B, float* Out,
                   int N, int C, int H, int Wd, int F, int KH, int KW,
                   int stride, int pad, int ho, int wo);

// mtl_conv2d_mps_f32 is the same 2-D cross-correlation forward via Apple's native
// MPSGraph convolution2D primitive (implicit-GEMM/Winograd internally) instead of
// the im2col+MPS-GEMM lowering. Same arguments and semantics as mtl_conv2d_f32.
// Returns 0 on success, nonzero on failure.
int mtl_conv2d_mps_f32(const float* X, const float* W, const float* B, float* Out,
                       int N, int C, int H, int Wd, int F, int KH, int KW,
                       int stride, int pad, int ho, int wo);

// mtl_conv_cache_cap_set (§T622) sets the effective MPSGraph conv cache cap (clamped to [1,16]),
// clears all resident graphs, and returns the previous cap. cap==1 reproduces the old single
// last-shape cache (per-call recompile for a multi-shape CNN) for the A/B benchmark. Test-only.
int mtl_conv_cache_cap_set(int cap);

// mtl_matmul_nocopy_set selects zero-copy operand wrapping (1, default) or the
// pooled-copy path (0) for mtl_matmul_f32; returns the previous value. A/B hook.
int mtl_matmul_nocopy_set(int on);

// mtl_conv2d_backward_f32 is the conv2d backward: (X,W,dO) → (dX,dW,dBias). One
// thread per output-gradient element (n,f,oy,ox) scatters into the shared dX/dW/dBias
// with atomic float adds. dX/dW/dBias are passed in pre-zeroed. Returns 0 on success,
// nonzero on failure.
int mtl_conv2d_backward_f32(const float* X, const float* W, const float* dO,
                            float* dX, float* dW, float* dBias,
                            int N, int C, int H, int Wd, int F, int KH, int KW,
                            int stride, int pad, int ho, int wo);

// Runs the complete CNN forward or mean cross-entropy and parameter gradients.
int mtl_cnn_graph_f32(const uintptr_t* in, const uintptr_t* out, const size_t* out_bytes,
                      const int* channels, const int* kernels, int depth, int batch, int side, int classes, int train);

uint32_t mtl_cnn_abs_bits(const float* data, size_t count);

void mtl_set_relative_attention_source(const char *source, size_t length);
int mtl_recorder_mha_relative128(void *rec, void *q, void *r, void *k, void *v, void *bias, void *sink, void *out,
    int heads, int kvHeads, int relativeDim, int relativeRows, int firstPos, int rows, int capacity, int window,
    float scale, int barrierBefore);

void mtl_set_inkling_stages_source(const char *source, size_t length);
int mtl_recorder_inkling_stage(void *rec, int kind, void *a, void *b, void *c, void *d, void *e,
    int width, int count, int rows, int position, int heads,
    float clip, float epsilon, float scale, int barrierBefore);

// One dispatch of a Qwen4 kernel. The arguments are bound in the order
// buffers, slab addresses, states, params.
typedef struct {
    int kernel;
    void *buffers[8];
    int bufferCount;
    const uintptr_t *slabs;
    int slabCount, writesSlabs;
    const uint32_t *states;
    size_t stateBytes;
    const void *params;
    size_t paramBytes;
    size_t groupMemory[2];
    size_t width, height;
    size_t groupThreads; // threads per group, or 0 if width counts threads
} Qwen4Dispatch;
int mtl_init_qwen4(const char *source, size_t length);
int mtl_record_qwen4(void *rec, const Qwen4Dispatch *d, int barrierBefore);

int mtl_init_gated_lfm(const char *source, size_t length);
int mtl_record_gated_short_convolution(void *rec, void *projected, void *filter, void *history, void *next_history,
    void *out, int width, int rows, int taps, int reset, int barrier_before);
int mtl_record_sigmoid_head_gate(void *rec, void *attention, void *gates, int head_width, int count, int gate_stride, int barrier_before);
int mtl_record_liquid_window(void *rec, void *old_k, void *old_v, void *current_k, void *current_v,
    void *new_k, void *new_v, int old_offset, int retained, int appended, int barrier_before);

int mtl_init_mamba2(const char *source, size_t length);
int mtl_recorder_mamba2_mix(void *rec, void *projected, void *filter, void *bias, void *history, void *next,
    void *a, void *skip, void *dtBias, void *gain, void *state, void *out, int rows, int heads,
    int headWidth, int groups, int taps, float eps, int reset, int barrierBefore,
    void *snapshot, size_t snapshotOffset, int checkpointRows);

#endif

// mtl_set_grid_sample_source hands over the grid_sample kernel source.
void mtl_set_grid_sample_source(const char *source, size_t length);
// mtl_grid_sample_f32 samples X[n,c,h,w] at G[n,points,2] into O[n,c,points]:
// bilinear, zero padding, PyTorch grid_sample semantics.
int mtl_grid_sample_f32(const float *X, const float *G, float *O, int n, int c, int h, int w, int points, int alignCorners);

void mtl_set_reflect_pad_source(const char *source, size_t length);
int mtl_reflect_pad2d_f32(const float *X, float *O, int planes, int h, int w,
                         int oh, int ow, int top, int left);

void mtl_set_maxpool2d_source(const char *source, size_t length);
int mtl_maxpool2d_f32(const float *X, float *O, int planes, int h, int w,
                     int oh, int ow, int kernel, int stride, int pad);
void mtl_set_resize2d_source(const char *source, size_t length);
int mtl_resize2d_f32(const float *X, float *O, const uint32_t *rows, const uint32_t *cols,
                     int planes, int h, int w, int oh, int ow, int mode);

int mtl_real_fft2_f32(const float *X, float *O, int planes, int h, int w, int norm, int inverse);

int mtl_conv_transpose_stride2_f32(const float *X, const float *W, const float *B, float *O,
                                int n, int ci, int h, int w, int co);
