#include <metal_stdlib>
using namespace metal;

// Qwen4 keeps several residual streams per token. Vector counts below are in
// float4 units. A SIMD group has 32 lanes.

struct StreamShape {
    uint streams, vectors;  // residual streams, vectors per stream
    uint stride, offset;    // floats per row of weights, first weight
    float epsilon;
};

// Adds a block output to every stream and normalizes the result for the next
// block. One SIMD group handles one stream of one row.
template<bool Add, bool Normalize>
inline void stream_step(device float4 *x, device const float4 *block, device const float *weights,
                        device const float4 *gain, device float4 *normed, constant StreamShape &p,
                        uint2 group, uint lane) {
    const uint stream = (group.y * p.streams + group.x) * p.vectors;
    float scale = 0;
    if (Add) {
        const float w = weights[group.y * p.stride + p.offset + group.x] / float(p.streams);
        scale = 2.0f / (1.0f + exp(-w));
    }
    float sum = 0;
    for (uint i = lane; i < p.vectors; i += 32) {
        float4 v = x[stream + i];
        if (Add) {
            v += block[group.y * p.vectors + i] * scale;
            x[stream + i] = v;
        }
        sum += dot(v, v);
    }
    if (!Normalize) return;
    const float rms = rsqrt(simd_sum(sum) / float(4 * p.vectors) + p.epsilon);
    for (uint i = lane; i < p.vectors; i += 32) {
        normed[stream + i] = x[stream + i] * rms * gain[group.x * p.vectors + i];
    }
}

#define STREAM_KERNEL(name, add, normalize) \
kernel void name(device float4 *x [[buffer(0)]], device const float4 *block [[buffer(1)]], \
    device const float *weights [[buffer(2)]], device const float4 *gain [[buffer(3)]], \
    device float4 *normed [[buffer(4)]], constant StreamShape &p [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
    stream_step<add, normalize>(x, block, weights, gain, normed, p, group, lane); \
}
STREAM_KERNEL(qwen4_stream_add, true, false)
STREAM_KERNEL(qwen4_stream_norm, false, true)
STREAM_KERNEL(qwen4_stream_add_norm, true, true)

kernel void qwen4_gate_input(device const float *down [[buffer(0)]], device float *low [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    // p = (streams, rank, stride, 0)
    const float v = down[at.y * p.z + at.x] / float(p.x);
    low[at.y * p.y + at.x] = v / (1.0f + exp(-v));
}

// Gates the normalized streams and averages them into one block input. The
// block adds its output to a zeroed buffer.
kernel void qwen4_stream_mix(device const float4 *normed [[buffer(0)]], device const float4 *gate [[buffer(1)]],
    device float4 *mixed [[buffer(2)]], device float4 *block [[buffer(3)]], constant uint4 &p [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]) {
    // p = (streams, vectors, 0, 0)
    float4 sum = 0;
    for (uint s = 0; s < p.x; ++s) {
        const uint i = (at.y * p.x + s) * p.y + at.x;
        sum += normed[i] / (1.0f + exp(-gate[i]));
    }
    mixed[at.y * p.y + at.x] = sum / float(p.x);
    block[at.y * p.y + at.x] = 0;
}

// The similarity of the n-gram key and a stream gates the n-gram value.
kernel void qwen4_ngram_gate(device const float4 *x [[buffer(0)]], device const float4 *key [[buffer(1)]],
    device const float4 *value [[buffer(2)]], device const float4 *queryGain [[buffer(3)]],
    device const float4 *keyGain [[buffer(4)]], device const float4 *convGain [[buffer(5)]],
    device float4 *gated [[buffer(6)]], device float4 *normed [[buffer(7)]], constant StreamShape &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint stream = (group.y * p.streams + group.x) * p.vectors, gains = group.x * p.vectors;
    float4 sums = 0; // query, key, value, query times key
    for (uint i = lane; i < p.vectors; i += 32) {
        const float4 q = x[stream + i], k = key[stream + i], v = value[group.y * p.vectors + i];
        sums += float4(dot(q, q), dot(k, k), dot(v, v), dot(q * queryGain[gains + i], k * keyGain[gains + i]));
    }
    sums = simd_sum(sums);
    const float width = float(4 * p.vectors);
    const float s = sums.w * rsqrt(sums.x / width + p.epsilon) * rsqrt(sums.y / width + p.epsilon) * rsqrt(width);
    const float gate = s == 0 ? 0.5f : 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(s), 1e-6f)), s)));
    const float rms = rsqrt(sums.z / width * gate * gate + p.epsilon);
    for (uint i = lane; i < p.vectors; i += 32) {
        const float4 v = value[group.y * p.vectors + i] * gate;
        gated[stream + i] = v;
        normed[stream + i] = v * rms * convGain[gains + i];
    }
}

// A dilated causal convolution per channel. rows holds the first row of the
// sequence in this batch and its slot. The top bit marks a new sequence.
kernel void qwen4_ngram_conv(device float4 *x [[buffer(0)]], device const float4 *gated [[buffer(1)]],
    device const float4 *normed [[buffer(2)]], device const float4 *history [[buffer(3)]],
    device const float4 *filter [[buffer(4)]], constant uint2 *rows [[buffer(5)]], constant uint4 &p [[buffer(6)]],
    uint2 at [[thread_position_in_grid]]) {
    // p = (vectors per row, taps, dilation, 0). The oldest tap comes first.
    const uint row = at.y - rows[at.y].x, slot = rows[at.y].y & 0x7fffffff, keep = (p.y - 1) * p.z;
    const bool fresh = rows[at.y].y >> 31;
    float4 sum = 0;
    for (uint tap = 0; tap < p.y; ++tap) {
        const uint back = (p.y - 1 - tap) * p.z;
        float4 v = 0;
        if (row >= back) v = normed[(at.y - back) * p.x + at.x];
        else if (!fresh) v = history[(slot * keep + keep + row - back) * p.x + at.x];
        sum += filter[tap * p.x + at.x] * v;
    }
    x[at.y * p.x + at.x] += gated[at.y * p.x + at.x] + sum / (1.0f + exp(-sum));
}

// Indexer keys live in pages of 32 positions that share the page table of the
// KV cache. A row holds the projected key of its position until its block is
// complete. The last row of a complete block then holds the key of the block.
struct IndexSlab { device half4 *keys; };

struct IndexShape {
    uint vectors, tableStride, block, rotaryHalf;
    float positionDiv, epsilon;
};

inline device half4 *index_row(device const IndexSlab *slabs, device const uint *table, uint pos, uint vectors) {
    const uint page = table[pos >> 5];
    return slabs[page >> 16].keys + ((page & 0xffff) * 32 + (pos & 31)) * vectors;
}

kernel void qwen4_index_append(device const float4 *keys [[buffer(0)]], device const uint *tables [[buffer(1)]],
    device const IndexSlab *slabs [[buffer(2)]], constant uint2 *states [[buffer(3)]],
    constant IndexShape &p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    const uint2 state = states[at.y];
    index_row(slabs, tables + state.x * p.tableStride, state.y, p.vectors)[at.x] = half4(keys[at.y * p.vectors + at.x]);
}

inline void rotate_pair(threadgroup float *v, device const float *inv, uint feature, uint half_, float position) {
    const float angle = position * inv[feature], c = cos(angle), s = sin(angle);
    const float a = v[feature], b = v[feature + half_];
    v[feature] = a * c - b * s;
    v[feature + half_] = a * s + b * c;
}

kernel void qwen4_index_pool(device const float4 *gain [[buffer(0)]], device const float *inv [[buffer(1)]],
    device const uint *tables [[buffer(2)]], device const IndexSlab *slabs [[buffer(3)]],
    constant uint2 *states [[buffer(4)]], constant IndexShape &p [[buffer(5)]],
    threadgroup float4 *key [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint2 state = states[group];
    if ((state.y + 1) % p.block != 0) return;
    const uint first = state.y + 1 - p.block;
    device half4 *members = index_row(slabs, tables + state.x * p.tableStride, first, p.vectors);
    float sum = 0;
    for (uint i = lane; i < p.vectors; i += 32) {
        float4 v = 0;
        for (uint j = 0; j < p.block; ++j) v += float4(members[j * p.vectors + i]);
        v /= float(p.block);
        key[i] = v;
        sum += dot(v, v);
    }
    const float rms = rsqrt(simd_sum(sum) / float(4 * p.vectors) + p.epsilon);
    for (uint i = lane; i < p.vectors; i += 32) key[i] *= rms * gain[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < p.rotaryHalf; i += 32)
        rotate_pair((threadgroup float *)key, inv, i, p.rotaryHalf, float(first) / p.positionDiv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < p.vectors; i += 32) members[(p.block - 1) * p.vectors + i] = half4(key[i]);
}

struct SelectShape {
    IndexShape index;
    uint heads, budget;    // query heads, blocks to keep
    uint first, capacity;  // first row of this dispatch, score columns per row
};

struct SelectScratch {
    float4 query[8 * 32];
    atomic_uint bins[256];
    uint2 counts[256];
    uint prefix, remaining;
};

// Lists the blocks that a row attends to in increasing order: all of them
// within the budget, or those with the highest score. Equal scores prefer the
// earlier block. One threadgroup of 256 handles a row.
kernel void qwen4_index_select(device const float4 *queries [[buffer(0)]], device const float4 *gain [[buffer(1)]],
    device const float *inv [[buffer(2)]], device float *scores [[buffer(3)]], device uint *selected [[buffer(4)]],
    device const uint *tables [[buffer(5)]], device const IndexSlab *slabs [[buffer(6)]],
    constant uint2 *states [[buffer(7)]], constant SelectShape &p [[buffer(8)]],
    threadgroup SelectScratch &t [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
    uint thread_ [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = p.first + group, vectors = p.index.vectors;
    const uint2 state = states[row];
    const uint blocks = (state.y + 1) / p.index.block;
    const uint lo = thread_ * blocks / 256, hi = (thread_ + 1) * blocks / 256;
    device uint *out = selected + row * p.budget;
    if (blocks <= p.budget) {
        for (uint b = lo; b < hi; ++b) out[b] = b;
        return;
    }
    // One SIMD group normalizes each query head.
    if (simd < p.heads) {
        float sum = 0;
        device const float4 *q = queries + (row * p.heads + simd) * vectors;
        for (uint i = lane; i < vectors; i += 32) sum += dot(q[i], q[i]);
        const float rms = rsqrt(simd_sum(sum) / float(4 * vectors) + p.index.epsilon);
        for (uint i = lane; i < vectors; i += 32) t.query[simd * vectors + i] = q[i] * rms * gain[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_; i < p.heads * p.index.rotaryHalf; i += 256) {
        const uint head = i / p.index.rotaryHalf, feature = i % p.index.rotaryHalf;
        rotate_pair((threadgroup float *)(t.query + head * vectors), inv, feature, p.index.rotaryHalf,
                    float(state.y) / p.index.positionDiv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *score = scores + group * p.capacity;
    device const uint *table = tables + state.x * p.index.tableStride;
    const float scale = rsqrt(float(4 * vectors));
    for (uint b = lo; b < hi; ++b) {
        device const half4 *key = index_row(slabs, table, (b + 1) * p.index.block - 1, vectors);
        float parts[8] = {0};
        for (uint i = 0; i < vectors; ++i) {
            const float4 k = float4(key[i]);
            for (uint h = 0; h < p.heads; ++h) parts[h] += dot(t.query[h * vectors + i], k);
        }
        float total = 0;
        for (uint h = 0; h < p.heads; ++h) total += max(parts[h] * scale, 0.0f);
        score[b] = total;
    }

    // Scores are not negative, so their bits order like their values. Find
    // the lowest selected score one byte at a time.
    if (thread_ == 0) t.prefix = 0, t.remaining = p.budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&t.bins[thread_], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = lo; b < hi; ++b) {
            const uint bits = as_type<uint>(score[b]);
            if (shift == 24 || bits >> (shift + 8) == t.prefix)
                atomic_fetch_add_explicit(&t.bins[(bits >> shift) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_ == 0) {
            uint digit = 255;
            for (;; --digit) {
                const uint n = atomic_load_explicit(&t.bins[digit], memory_order_relaxed);
                if (n >= t.remaining || digit == 0) break;
                t.remaining -= n;
            }
            t.prefix = t.prefix << 8 | digit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint limit = t.prefix, ties = t.remaining;
    uint2 count = 0;
    for (uint b = lo; b < hi; ++b) {
        const uint bits = as_type<uint>(score[b]);
        count += uint2(bits > limit, bits == limit);
    }
    t.counts[thread_] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_ == 0) {
        uint2 before = 0;
        for (uint i = 0; i < 256; ++i) {
            const uint2 n = t.counts[i];
            t.counts[i] = before;
            before += n;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 before = t.counts[thread_];
    for (uint b = lo; b < hi; ++b) {
        const uint bits = as_type<uint>(score[b]);
        const bool above = bits > limit, tie = bits == limit;
        if (above || (tie && before.y < ties)) out[before.x + min(before.y, ties)] = b;
        before += uint2(above, tie);
    }
}

struct SparseShape {
    uint heads, kvHeads, vectors;  // vectors per head
    uint tableStride, block, budget, rotaryHalf;
    uint first;  // first row of this dispatch
    float positionDiv, scale;
};

struct SparseSlab { device half4 *keys, *values; };

// One value for each query head that a threadgroup handles.
template <uint G> struct SparseGroup {
    typedef vec<float, G> type;
    static float at(type v, uint h) { return v[h]; }
    static type dots(thread const float4 *q, float4 key) {
        type d;
        for (uint h = 0; h < G; ++h) d[h] = dot(q[h], key);
        return d;
    }
};
template <> struct SparseGroup<1> {
    typedef float type;
    static float at(type v, uint) { return v; }
    static type dots(thread const float4 *q, float4 key) { return dot(q[0], key); }
};

struct SparseScratch {
    float4 query[4 * 64];
    float4 peaks[8], sums[8];
};

// The positions that a row attends to: the selected blocks and, as the last
// entry, the positions after the last complete block.
struct SparseRow {
    device const uint *list, *table;
    device const SparseSlab *slabs;
    uint complete, kept, tail;  // complete blocks, selected ones, positions after them
    uint block, kvRow, kvHead;

    uint entries() const { return kept + (tail != 0); }
    uint size(uint entry) const { return entry < kept ? block : tail; }
    // The keys and values of an entry are kvRow vectors apart.
    SparseSlab at(uint entry) const {
        const uint pos = (entry < kept ? list[entry] : complete) * block, page = table[pos >> 5];
        const uint offset = ((page & 0xffff) * 32 + (pos & 31)) * kvRow + kvHead;
        return {slabs[page >> 16].keys + offset, slabs[page >> 16].values + offset};
    }
};

// Scores K positions for the heads of a group. Fixed loop bounds keep the
// sums in registers. V is the number of vectors, or zero to take the argument.
template <uint G, uint V, uint K, typename T>
static void sparse_scores(device const half4 *keys, uint kvRow, threadgroup const float4 *q, uint vectors, float scale,
                          device T *weights, thread T &peak) {
    T s[K] = {};
    for (uint i = 0; i < (V != 0 ? V : vectors); ++i) {
        float4 query[G];
        for (uint h = 0; h < G; ++h) query[h] = q[h * (V != 0 ? V : vectors) + i];
        for (uint k = 0; k < K; ++k) s[k] += SparseGroup<G>::dots(query, float4(keys[k * kvRow + i]));
    }
    for (uint k = 0; k < K; ++k) peak = max(peak, weights[k] = s[k] * scale);
}

template <uint G, uint K, typename T>
static void sparse_values(device const half4 *values, uint kvRow, device const T *weights, thread float4 *total) {
    for (uint k = 0; k < K; ++k) {
        const float4 value = float4(values[k * kvRow]);
        const T w = weights[k];
        for (uint h = 0; h < G; ++h) total[h] += SparseGroup<G>::at(w, h) * value;
    }
}

// Attention over the positions of SparseRow. One threadgroup of 256 handles
// G query heads of one row, which share a KV head. Many rows are fastest with
// four heads, which read the keys and values together. A single row gains more
// from the parallelism of one head per group.
template <uint G, typename T = typename SparseGroup<G>::type>
kernel void qwen4_sparse_attention(device const float *queries [[buffer(0)]], device const float *inv [[buffer(1)]],
    device const uint *selected [[buffer(2)]], device T *weightRows [[buffer(3)]],
    device float4 *out [[buffer(4)]], device const uint *tables [[buffer(5)]], device const SparseSlab *slabs [[buffer(6)]],
    constant uint2 *states [[buffer(7)]], constant SparseShape &p [[buffer(8)]],
    threadgroup SparseScratch &t [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]], uint thread_ [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint vectors = p.vectors, dim = 4 * vectors, heads = G, y = p.first + group.y;
    const uint2 state = states[y];
    SparseRow row;
    row.list = selected + y * p.budget, row.table = tables + state.x * p.tableStride, row.slabs = slabs;
    row.complete = (state.y + 1) / p.block, row.kept = min(row.complete, p.budget), row.tail = (state.y + 1) % p.block;
    row.block = p.block, row.kvRow = p.kvHeads * vectors;
    row.kvHead = group.x * heads / (p.heads / p.kvHeads) * vectors;
    const uint entries = row.entries(), count = row.kept * p.block + row.tail;
    device T *weights = weightRows + (group.y * (p.heads / heads) + group.x) * (p.budget + 1) * p.block;

    const uint base = (y * p.heads + group.x * heads) * vectors;
    device const float4 *source = (device const float4 *)queries + base;
    for (uint i = thread_; i < heads * vectors; i += 256) t.query[i] = source[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_; i < heads * p.rotaryHalf; i += 256)
        rotate_pair((threadgroup float *)t.query + i / p.rotaryHalf * dim, inv, i % p.rotaryHalf, p.rotaryHalf,
                    float(state.y) / p.positionDiv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    T peak = -INFINITY;
    for (uint e = thread_; e < entries; e += 256) {
        device const half4 *keys = row.at(e).keys;
        device T *w = weights + e * p.block;
        const uint size = row.size(e);
        if (vectors == 64 && size == 4) {
            sparse_scores<G, 64, 4>(keys, row.kvRow, t.query, vectors, p.scale, w, peak);
            continue;
        }
        for (uint k = 0; k < size; ++k)
            sparse_scores<G, 0, 1>(keys + k * row.kvRow, row.kvRow, t.query, vectors, p.scale, w + k, peak);
    }
    ((threadgroup T *)t.peaks)[simd] = simd_max(peak);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    peak = ((threadgroup T *)t.peaks)[0];
    for (uint i = 1; i < 8; ++i) peak = max(peak, ((threadgroup T *)t.peaks)[i]);
    T sum = 0;
    for (uint j = thread_; j < count; j += 256) {
        const T w = exp(weights[j] - peak);
        weights[j] = w;
        sum += w;
    }
    ((threadgroup T *)t.sums)[simd] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // A quad splits the entries for one vector of the output.
    const uint lane = thread_ / 4;
    if (lane >= vectors) return;
    float4 total[G] = {};
    for (uint e = thread_ % 4; e < entries; e += 4) {
        device const half4 *values = row.at(e).values + lane;
        device const T *w = weights + e * p.block;
        const uint size = row.size(e);
        if (size == 4) {
            sparse_values<G, 4>(values, row.kvRow, w, total);
            continue;
        }
        for (uint k = 0; k < size; ++k) sparse_values<G, 1>(values + k * row.kvRow, row.kvRow, w + k, total);
    }
    sum = 0;
    for (uint i = 0; i < 8; ++i) sum += ((threadgroup T *)t.sums)[i];
    for (uint h = 0; h < heads; ++h) {
        const float4 v = quad_sum(total[h]) / SparseGroup<G>::at(sum, h);
        if (thread_ % 4 == 0) out[base + h * vectors + lane] = v;
    }
}

template [[host_name("qwen4_sparse_attention_1")]] kernel decltype(qwen4_sparse_attention<1>) qwen4_sparse_attention<1>;
template [[host_name("qwen4_sparse_attention_4")]] kernel decltype(qwen4_sparse_attention<4>) qwen4_sparse_attention<4>;
