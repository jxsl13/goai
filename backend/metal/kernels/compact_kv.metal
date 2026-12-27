#include <metal_stdlib>
using namespace metal;

struct KVAppend {
    uint kOffset, kStride, vOffset, vStride;
    uint destination, destinationStride, rows, width, values;
};

// The byte plane stores one signed byte per value in token-major rows.
// The half plane stores one scale for each group of 32 values.
kernel void pack_q8_kv(device const float *keys [[buffer(0)]],
                       device const float *values [[buffer(1)]],
                       device char *keysQ8 [[buffer(2)]],
                       device char *valuesQ8 [[buffer(3)]],
                       constant KVAppend &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint block = 4 * group.x + simd;
    uint feature = block * 32;
    if (feature >= p.width) return;
    uint row = group.y;
    float k = keys[p.kOffset + row * p.kStride + feature + lane];
    float v = values[p.vOffset + row * p.vStride + feature + lane];
    float2 peak = float2(simd_max(abs(k)), simd_max(abs(v)));
    half2 steps = half2(peak / 127.0f);
    uint index = p.destination + row * p.destinationStride + feature;
    if (lane == 0) {
        ((device half *)(keysQ8 + p.values))[index / 32] = steps.x;
        ((device half *)(valuesQ8 + p.values))[index / 32] = steps.y;
    }
    float2 reciprocal = select(float2(0), float2(127) / peak, steps != half2(0));
    float2 rounded = clamp(rint(float2(k, v) * reciprocal), -127.0f, 127.0f);
    keysQ8[index + lane] = char(rounded.x);
    valuesQ8[index + lane] = char(rounded.y);
}

constant ushort cacheHead [[function_constant(0)]];
constant bool byteCache [[function_constant(1)]];
// Paged Q8 slabs may keep their values in four bits per channel.
constant bool nibbleValuesSet [[function_constant(2)]];
constant bool nibbleValues = is_function_constant_defined(nibbleValuesSet) && nibbleValuesSet;

struct KVAttention {
    uint queries, keys, heads, kvHeads, chunks, values, causal;
    float scale;
    uint window;
};

inline uint compact_key_limit(constant KVAttention &p, uint row) {
    uint remaining = p.queries - 1 - row;
    return p.causal ? p.keys - min(p.keys, remaining) : p.keys;
}

// A sliding window trails the row's own position, also when the row attends
// to the keys after it (non-causal): it starts window keys before the key
// the row would end at causally.
inline uint compact_window_start(constant KVAttention &p, uint row, uint span) {
    uint own = p.keys - min(p.keys, p.queries - 1 - row);
    return own - min(own, span);
}

template<ushort Dim>
struct PartialAttention {
    float maximum, mass;
    float2 sum[Dim / 2];
};

inline float4 q8_values(uint packed) {
    return float4(as_type<char4>(packed));
}

// Partial results of the keys that several sequences share. Row and head
// follow each other within a part. The softmax states follow all parts, with
// maxima in units of log2.
struct SharedPrefix {
    device const float *data;
    uint parts, rows, index; // index of the row and head within a part
};

template<ushort Dim, ushort HeadStride, bool Split = false, bool Shared = false>
inline void merge_compact_attention(device float *out, constant KVAttention &p,
    threadgroup PartialAttention<Dim> *partial, uint qRow, ushort lane, float sink = -INFINITY,
    SharedPrefix prefix = {}) {
    constexpr ushort columns = (Dim + 63) / 64;
    // The learned sink is one extra softmax score with a zero value row.
    float m = sink;
    float mass = sink == -INFINITY ? 0.0f : 1.0f;
    float2 sumsOut[columns] = {};
    if (Shared) {
        device const float2 *stats = (device const float2 *)(prefix.data + ulong(prefix.parts) * prefix.rows * Dim);
        for (uint part = 0; part < prefix.parts; part++) {
            uint at = part * prefix.rows + prefix.index;
            float2 state = stats[at];
            state.x *= M_LN2_F;
            if (state.y == 0.0f) continue;
            float maximum = max(m, state.x);
            float a = exp(m - maximum), b = exp(state.x - maximum);
            mass = a * mass + b * state.y;
            m = maximum;
            device const float2 *values = (device const float2 *)(prefix.data + ulong(at) * Dim);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < columns; i++) sumsOut[i] = a * sumsOut[i] + b * values[i * 32 + lane];
        }
    }
    for (uint c = 0; c < p.chunks; c++) {
        float a = 0.0f, b = 0.0f;
        uint valid = 0;
        if (lane == 0) {
            float other = partial[c*HeadStride].maximum;
            float maximum = max(m, other);
            if (maximum != -INFINITY) {
                a = exp(m - maximum);
                b = exp(other - maximum);
                mass = a * mass + b * partial[c*HeadStride].mass;
                m = maximum;
                valid = 1;
            }
        }
        a = simd_broadcast_first(a);
        b = simd_broadcast_first(b);
        if (simd_broadcast_first(valid)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < columns; i++) {
                uint index = i * 32 + lane;
                if (index < Dim / 2) sumsOut[i] = a * sumsOut[i] + b * partial[c*HeadStride].sum[index];
            }
        }
    }
    float total = max(1.0f, simd_broadcast_first(mass));
    device float2 *dst = (device float2 *)(out + qRow);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < columns; i++) {
        uint index = i * 32 + lane;
        if (index < Dim / 2) dst[index] = Split ? sumsOut[i] : sumsOut[i] / total;
    }
    if (Split && lane == 0) {
        out[qRow + Dim] = m;
        out[qRow + Dim + 1] = mass;
    }
}

template<ushort Dim, ushort lanesPerKey>
inline void publish_compact_partial(threadgroup PartialAttention<Dim> &partial,
    float m, float mass, thread float4 *sums, ushort lane) {
    #pragma clang loop unroll(full)
    for (ushort offset = lanesPerKey; offset < 32; offset <<= 1) {
        float previous = simd_shuffle_xor(m, offset), weight = simd_shuffle_xor(mass, offset);
        float maximum = max(m, previous);
        float a = maximum == -INFINITY ? 0.0f : exp(m - maximum);
        float b = maximum == -INFINITY ? 0.0f : exp(previous - maximum);
        mass = a * mass + b * weight;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) sums[i] = a * sums[i] + b * simd_shuffle_xor(sums[i], offset);
        m = maximum;
    }
    if (lane < Dim / 16) {
        if (lane == 0) {
            partial.maximum = m;
            partial.mass = mass;
        }
        for (ushort i = 0; i < 4; i++) {
            partial.sum[8 * lane + 2 * i] = sums[i].xy;
            partial.sum[8 * lane + 2 * i + 1] = sums[i].zw;
        }
    }
}

// A physical page address stores the slab in the high 16 bits and its local page in the low 16.
struct KVSlab {
    device half *keys;
    device half *values;
};

inline uint slab_token(uint page, uint position) {
    return ((page & 0xFFFFu) << 5) | (position & 31);
}

// A Q8 page holds 32 token rows of signed bytes, then one binary16 scale
// for each group of 32 bytes: 34 bytes per channel instead of 64.
inline uint q8_page_base(uint page, uint width) {
    return (page & 0xFFFFu) * 34 * width;
}

// A page of four-bit values holds 32 token rows of codes, then the binary16
// step and minimum of each group of 32 values: 20 bytes per channel. Every
// 32-bit word holds eight values, the first four in the low nibbles.
inline uint q4_page_base(uint page, uint width) {
    return (page & 0xFFFFu) * 20 * width;
}

inline float4 q4_low(uint word) {
    return float4(as_type<uchar4>(word & 0x0F0F0F0Fu));
}

inline float4 q4_high(uint word) {
    return float4(as_type<uchar4>((word >> 4) & 0x0F0F0F0Fu));
}

// Four, eight or sixteen adjacent lanes consume one K/V vector. Each
// active lane handles sixteen features regardless of the head dimension.
template<ushort Dim, bool Split = false, bool Paged = false>
inline void compact_attention(device const float *q, device const uchar *k,
    device const uchar *v, device float *out, constant KVAttention &p,
    threadgroup PartialAttention<Dim> *partial, uint head, uint qOffset, uint oOffset,
    uint firstKey, uint keysForChunks, uint keyLimit, ushort lane, ushort chunk,
    device const KVSlab *slabs = nullptr, device const uint *table = nullptr,
    float sink = -INFINITY) {
    constexpr ushort lanesPerKey = Dim == 64 ? 4 : (Dim <= 128 ? 8 : 16);
    uint kvHead = head / (p.heads / p.kvHeads);
    uint per = (keysForChunks + p.chunks - 1) / p.chunks;
    uint start = firstKey + chunk * per;
    uint end = min(start + per, keyLimit);
    uint part = lane % lanesPerKey;
    uint feature = part * 16;
    float4 query[4] = {};
    if (feature < Dim) {
        device const float *src = q + qOffset + feature;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) {
            query[i] = float4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
        }
    }

    device const half *ks = (device const half *)(k + p.values);
    device const half *vs = (device const half *)(v + p.values);
    float m = -INFINITY, mass = 0.0f;
    float4 sums[4] = {};
    for (uint key = start + lane / lanesPerKey; key < end; key += 32 / lanesPerKey) {
        uint at = (key * p.kvHeads + kvHead) * Dim + feature;
        uint scaleAt = at / 32;
        device const uchar *keySlab = k;
        device const uchar *valueSlab = v;
        device const half *keyScales = ks;
        device const half *valueScales = vs;
        uint valueAt = 0;
        if (Paged) {
            uint page = table[key >> 5];
            const device KVSlab &slab = slabs[page >> 16];
            keySlab = (device const uchar *)slab.keys;
            valueSlab = (device const uchar *)slab.values;
            if (byteCache) {
                uint width = p.kvHeads * Dim;
                uint base = q8_page_base(page, width);
                uint inPage = (key & 31) * width + kvHead * Dim + feature;
                at = base + inPage;
                scaleAt = inPage / 32;
                keyScales = (device const half *)(keySlab + base + 32 * width);
                if (nibbleValues) {
                    uint valueBase = q4_page_base(page, width);
                    valueAt = valueBase + inPage / 2;
                    valueScales = (device const half *)(valueSlab + valueBase + 16 * width);
                } else {
                    valueAt = at;
                    valueScales = (device const half *)(valueSlab + base + 32 * width);
                }
            } else {
                at = (slab_token(page, key) * p.kvHeads + kvHead) * Dim + feature;
            }
        }
        float score = 0.0f;
        uint4 vw = {};
        float valueScale = 1.0f, valueMinimum = 0.0f;
        if (feature < Dim) {
            if (byteCache) {
                uint4 kw = *(device const uint4 *)(keySlab + at);
                if (Paged && nibbleValues) {
                    vw.xy = *(device const uint2 *)(valueSlab + valueAt);
                    half2 range = ((device const half2 *)valueScales)[scaleAt];
                    valueScale = float(range.x);
                    valueMinimum = float(range.y);
                } else {
                    vw = *(device const uint4 *)(valueSlab + (Paged ? valueAt : at));
                    valueScale = float(valueScales[scaleAt]);
                }
                score = dot(query[0], q8_values(kw.x)) + dot(query[1], q8_values(kw.y)) +
                        dot(query[2], q8_values(kw.z)) + dot(query[3], q8_values(kw.w));
                score *= float(keyScales[scaleAt]);
            } else {
                device const half4 *keys = (device const half4 *)((device const half *)keySlab + at);
                score = dot(query[0], float4(keys[0])) + dot(query[1], float4(keys[1])) +
                        dot(query[2], float4(keys[2])) + dot(query[3], float4(keys[3]));
            }
        }
        #pragma clang loop unroll(full)
        for (ushort offset = 1; offset < lanesPerKey; offset <<= 1)
            score += simd_shuffle_xor(score, offset);
        score *= p.scale;

        float maximum = max(m, score);
        float previousWeight = exp(m - maximum), weight = exp(score - maximum);
        mass = previousWeight * mass + weight;
        if (feature < Dim) {
            if (byteCache) {
                float scaledWeight = weight * valueScale;
                if (Paged && nibbleValues) {
                    float shift = weight * valueMinimum;
                    sums[0] = previousWeight * sums[0] + (scaledWeight * q4_low(vw.x) + shift);
                    sums[1] = previousWeight * sums[1] + (scaledWeight * q4_high(vw.x) + shift);
                    sums[2] = previousWeight * sums[2] + (scaledWeight * q4_low(vw.y) + shift);
                    sums[3] = previousWeight * sums[3] + (scaledWeight * q4_high(vw.y) + shift);
                } else {
                    sums[0] = previousWeight * sums[0] + scaledWeight * q8_values(vw.x);
                    sums[1] = previousWeight * sums[1] + scaledWeight * q8_values(vw.y);
                    sums[2] = previousWeight * sums[2] + scaledWeight * q8_values(vw.z);
                    sums[3] = previousWeight * sums[3] + scaledWeight * q8_values(vw.w);
                }
            } else {
                device const half4 *values = (device const half4 *)((device const half *)valueSlab + at);
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < 4; i++)
                    sums[i] = previousWeight * sums[i] + weight * float4(values[i]);
            }
        }
        m = maximum;
    }
    publish_compact_partial<Dim, lanesPerKey>(partial[chunk], m, mass, sums, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (chunk != 0) return;

    merge_compact_attention<Dim, 1, Split>(out,p,partial,oOffset,lane,sink);
}

template<bool Paged = false>
inline void compact_attention_row(device const float *q, device const uchar *k,
    device const uchar *v, device float *out, constant KVAttention &p,
    threadgroup float *scratch, uint head, uint qOffset, uint oOffset,
    uint firstKey, uint keysForChunks, uint keyLimit, ushort lane, ushort chunk,
    device const KVSlab *slabs = nullptr, device const uint *table = nullptr, float sink = -INFINITY) {
    switch (cacheHead) {
        case 64: compact_attention<64, false, Paged>(q, k, v, out, p, (threadgroup PartialAttention<64> *)scratch, head, qOffset, oOffset, firstKey, keysForChunks, keyLimit, lane, chunk, slabs, table, sink); break;
        case 96: compact_attention<96, false, Paged>(q, k, v, out, p, (threadgroup PartialAttention<96> *)scratch, head, qOffset, oOffset, firstKey, keysForChunks, keyLimit, lane, chunk, slabs, table, sink); break;
        case 128: compact_attention<128, false, Paged>(q, k, v, out, p, (threadgroup PartialAttention<128> *)scratch, head, qOffset, oOffset, firstKey, keysForChunks, keyLimit, lane, chunk, slabs, table, sink); break;
        case 256: compact_attention<256, false, Paged>(q, k, v, out, p, (threadgroup PartialAttention<256> *)scratch, head, qOffset, oOffset, firstKey, keysForChunks, keyLimit, lane, chunk, slabs, table, sink); break;
    }
}

kernel void mha_compact_kv(device const float *q [[buffer(0)]],
                           device const uchar *k [[buffer(1)]],
                           device const uchar *v [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant KVAttention &p [[buffer(4)]],
                           threadgroup float *scratch [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint offset = (group.y * p.heads + group.x) * cacheHead;
    uint end = compact_key_limit(p, group.y);
    uint span = p.window == 0 ? p.keys : p.window;
    uint start = compact_window_start(p, group.y, span);
    // Non-causal rows also cover the keys past their own position.
    uint covered = span + end - (p.keys - min(p.keys, p.queries - 1 - group.y));
    compact_attention_row(q, k, v, out, p, scratch, group.x, offset, offset, start, covered, end, lane, chunk);
}

kernel void mha_compact_kv_sinks(device const float *q [[buffer(0)]],
    device const uchar *k [[buffer(1)]], device const uchar *v [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    device const float *sinks [[buffer(5)]], constant uint &window [[buffer(6)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint limit = compact_key_limit(p, group.y);
    uint visible = window == 0 ? limit : min(window, limit);
    uint offset = (group.y*p.heads + group.x)*cacheHead;
    compact_attention_row(q,k,v,out,p,scratch,group.x,offset,offset,limit-visible,visible,limit,lane,chunk,
                          nullptr,nullptr,sinks[group.x]);
}

// Decode one query with multiple threadgroups per head. The last two
// elements of each partition hold its local softmax maximum and mass.
kernel void mha_q8_decode_partials256(device const float *q [[buffer(0)]],
    device const uchar *k [[buffer(1)]], device const uchar *v [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    constant uint &partitions [[buffer(5)]], threadgroup PartialAttention<256> *scratch [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort chunk [[simdgroup_index_in_threadgroup]]) {
    constexpr uint dim = 256;
    uint span = (p.keys + partitions - 1) / partitions;
    uint start = group.y * span;
    uint offset = (group.x * partitions + group.y) * (dim + 2);
    compact_attention<dim, true>(q, k, v, out, p, scratch, group.x, group.x * dim, offset,
                                 start, span, min(start + span, p.keys), lane, chunk);
}

kernel void mha_q8_decode_merge256(device const float2 *partials [[buffer(0)]],
    device float2 *out [[buffer(1)]], constant uint &partitions [[buffer(2)]],
    uint head [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint features = 256 / 2, stride = features + 1;
    device const float2 *first = partials + head * partitions * stride;
    float m = -INFINITY, mass = 0.f;
    float2 sums[4] = {};
    for (uint part = 0; part < partitions; part++) {
        device const float2 *current = first + part * stride;
        float2 stats = current[features];
        if (stats.y == 0.f) continue;
        float maximum = max(m, stats.x);
        float a = exp(m - maximum), b = exp(stats.x - maximum);
        mass = a * mass + b * stats.y;
        m = maximum;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) sums[i] = a * sums[i] + b * current[i * 32 + lane];
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; i++) out[head * features + i * 32 + lane] = sums[i] / max(1.f, mass);
}

// Each metadata row stores a sequence's cache base and current position.
kernel void mha_compact_half_batch(device const float *q [[buffer(0)]],
    device const half *k [[buffer(1)]], device const half *v [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    constant uint2 *sequences [[buffer(5)]], constant uint4 &strides [[buffer(6)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint2 state = sequences[group.y];
    uint qOffset = group.y*strides.x + group.x*cacheHead;
    uint oOffset = (group.y*p.heads + group.x)*cacheHead;
    uint end = state.y + 1;
    uint start = strides.z == 0 ? 0 : end - min(end, strides.z);
    compact_attention_row(q,(device const uchar *)(k + state.x),(device const uchar *)(v + state.x),
        out,p,scratch,group.x,qOffset,oOffset,start,end-start,end,lane,chunk);
}

kernel void mha_paged_half_batch(device const float *q [[buffer(0)]],
    device const KVSlab *slabs [[buffer(1)]], device const uint *tables [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    constant uint2 *sequences [[buffer(5)]], constant uint4 &strides [[buffer(6)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint2 state = sequences[group.y];
    uint qOffset = group.y*strides.x + group.x*cacheHead;
    uint oOffset = (group.y*p.heads + group.x)*cacheHead;
    uint end = state.y + 1;
    uint start = strides.z == 0 ? 0 : end - min(end, strides.z);
    compact_attention_row<true>(q,nullptr,nullptr,out,p,scratch,group.x,qOffset,oOffset,
        start,end-start,end,lane,chunk,slabs,tables + state.x*strides.y);
}

struct BatchedKVAppend {
    uint qStride, kStride, vStride, kOffset, vOffset, qHeads, kvHeads, dim, rotaryDim;
    float positionDiv, gain;
    uint interleaved;
};

template<bool Paged>
inline void append_half_batch(device float *q, device const float *k,
    device const float *v, device const float *inv, device half *keys, device half *values,
    constant BatchedKVAppend &p, constant uint2 *sequences, uint2 gid,
    device const KVSlab *slabs = nullptr, device const uint *tables = nullptr, uint tableStride = 0) {
    uint halfDim = p.dim/2, qPairs = p.qHeads*halfDim;
    uint row = gid.y, pair = gid.x, feature = pair%halfDim;
    uint2 state = sequences[row];
    uint rotaryHalf = p.rotaryDim / 2;
    bool rotate = feature < rotaryHalf;
    if (pair < qPairs && !rotate) return;
    float angle = rotate ? (float(state.y)/p.positionDiv)*inv[feature] : 0.f;
    float cosine = cos(angle)*p.gain, sine = sin(angle)*p.gain;
    uint real = !rotate || p.interleaved ? 2*feature : feature;
    uint imag = !rotate || p.interleaved ? 1 : rotaryHalf;
    if (pair < qPairs) {
        uint at = row*p.qStride + (pair/halfDim)*p.dim + real;
        float a = q[at], b = q[at+imag];
        q[at] = fma(-b,sine,a*cosine);
        q[at+imag] = fma(a,sine,b*cosine);
    } else {
        uint col = ((pair-qPairs)/halfDim)*p.dim + real;
        uint from = row*p.kStride + p.kOffset + col;
        uint dest = state.x + state.y*p.kvHeads*p.dim + col;
        if (Paged) {
            uint page = tables[state.x*tableStride + (state.y >> 5)];
            const device KVSlab &slab = slabs[page >> 16];
            keys = slab.keys;
            values = slab.values;
            dest = slab_token(page, state.y)*p.kvHeads*p.dim + col;
        }
        float a = k[from], b = k[from+imag];
        keys[dest] = half(rotate ? fma(-b,sine,a*cosine) : a);
        keys[dest+imag] = half(rotate ? fma(a,sine,b*cosine) : b);
        uint value = row*p.vStride + p.vOffset + col;
        values[dest] = half(v[value]);
        values[dest+imag] = half(v[value+imag]);
    }
}

kernel void rope_append_half_batch(device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
    device const float *inv [[buffer(3)]], device half *keys [[buffer(4)]],
    device half *values [[buffer(5)]], constant BatchedKVAppend &p [[buffer(6)]],
    constant uint2 *sequences [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    append_half_batch<false>(q,k,v,inv,keys,values,p,sequences,gid);
}

kernel void rope_append_paged_half_batch(device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
    device const float *inv [[buffer(3)]], device const KVSlab *slabs [[buffer(4)]],
    device const uint *tables [[buffer(5)]], constant BatchedKVAppend &p [[buffer(6)]],
    constant uint2 *sequences [[buffer(7)]], constant uint &tableStride [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
    append_half_batch<true>(q,k,v,inv,nullptr,nullptr,p,sequences,gid,slabs,tables,tableStride);
}

// One SIMD group quantizes 32 adjacent K and V channels of one row into
// its paged Q8 block. Leading groups rotate query pairs in place.
kernel void rope_append_paged_q8_batch(device float *q [[buffer(0)]],
    device const float *k [[buffer(1)]], device const float *v [[buffer(2)]],
    device const float *inv [[buffer(3)]], device const KVSlab *slabs [[buffer(4)]],
    device const uint *tables [[buffer(5)]], constant BatchedKVAppend &p [[buffer(6)]],
    constant uint2 *sequences [[buffer(7)]], constant uint &tableStride [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint halfDim = p.dim/2, qPairs = p.qHeads*halfDim, qGroups = (qPairs + 31)/32;
    uint row = group.y, rotaryHalf = p.rotaryDim/2;
    uint2 state = sequences[row];
    if (group.x < qGroups) {
        uint pair = group.x*32 + lane, feature = pair%halfDim;
        if (pair >= qPairs || feature >= rotaryHalf) return;
        float angle = (float(state.y)/p.positionDiv)*inv[feature];
        float cosine = cos(angle)*p.gain, sine = sin(angle)*p.gain;
        uint real = p.interleaved ? 2*feature : feature;
        uint imag = p.interleaved ? 1 : rotaryHalf;
        uint at = row*p.qStride + (pair/halfDim)*p.dim + real;
        float a = q[at], b = q[at+imag];
        q[at] = fma(-b,sine,a*cosine);
        q[at+imag] = fma(a,sine,b*cosine);
        return;
    }
    uint col = (group.x - qGroups)*32 + lane, feature = col%p.dim;
    uint from = row*p.kStride + p.kOffset;
    float key = k[from + col];
    if (feature < p.rotaryDim) {
        bool imag = p.interleaved ? (feature & 1) != 0 : feature >= rotaryHalf;
        uint pairFeature = p.interleaved ? feature/2 : feature - (imag ? rotaryHalf : 0);
        uint partner = p.interleaved ? feature ^ 1 : (imag ? feature - rotaryHalf : feature + rotaryHalf);
        float other = k[from + col - feature + partner];
        float angle = (float(state.y)/p.positionDiv)*inv[pairFeature];
        float cosine = cos(angle)*p.gain, sine = sin(angle)*p.gain;
        key = imag ? fma(other,sine,key*cosine) : fma(-other,sine,key*cosine);
    }
    float value = v[row*p.vStride + p.vOffset + col];
    float2 peak = float2(simd_max(abs(key)), simd_max(abs(value)));
    half2 steps = half2(peak / 127.0f);
    uint page = tables[state.x*tableStride + (state.y >> 5)];
    const device KVSlab &slab = slabs[page >> 16];
    uint width = p.kvHeads*p.dim, base = q8_page_base(page, width);
    uint inPage = (state.y & 31)*width + col;
    device char *keys = (device char *)slab.keys + base;
    if (nibbleValues) {
        // Four-bit values span their block's own range instead of a
        // symmetric one, which keeps more of the value's precision.
        half low = half(simd_min(value));
        half step = half((simd_max(value) - float(low)) / 15.0f);
        uint code = step > 0 ? uint(clamp(rint((value - float(low)) / float(step)), 0.0f, 15.0f)) : 0;
        uint word = code << ((lane & 3)*8 + (lane & 4));
        word |= simd_shuffle_xor(word, 1);
        word |= simd_shuffle_xor(word, 2);
        word |= simd_shuffle_xor(word, 4);
        device uchar *codes = (device uchar *)slab.values + q4_page_base(page, width);
        if ((lane & 7) == 0) *(device uint *)(codes + inPage/2) = word;
        if (lane == 0) {
            ((device half2 *)(codes + 16*width))[inPage/32] = half2(step, low);
            ((device half *)(keys + 32*width))[inPage/32] = steps.x;
        }
        float reciprocal = steps.x == 0 ? 0.0f : 127.0f / peak.x;
        keys[inPage] = char(clamp(rint(key * reciprocal), -127.0f, 127.0f));
        return;
    }
    device char *values = (device char *)slab.values + base;
    if (lane == 0) {
        ((device half *)(keys + 32*width))[inPage/32] = steps.x;
        ((device half *)(values + 32*width))[inPage/32] = steps.y;
    }
    float2 reciprocal = select(float2(0), float2(127) / peak, steps != half2(0));
    float2 rounded = clamp(rint(float2(key, value) * reciprocal), -127.0f, 127.0f);
    keys[inPage] = char(rounded.x);
    values[inPage] = char(rounded.y);
}

struct InterleavedRoPE {
    uint qHeads, kvHeads, dim, position;
    float positionDiv;
};

kernel void rope_interleaved_qk(device float *q [[buffer(0)]], device float *k [[buffer(1)]],
    device const float *inv [[buffer(2)]], constant InterleavedRoPE &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint halfDim = p.dim/2, qPairs = p.qHeads*halfDim;
    bool query = gid.x < qPairs;
    uint pair = query ? gid.x : gid.x-qPairs;
    uint heads = query ? p.qHeads : p.kvHeads;
    device float *x = query ? q : k;
    uint at = gid.y*heads*p.dim + 2*pair;
    float angle = (float(p.position+gid.y)/p.positionDiv)*inv[pair%halfDim];
    float cosine = cos(angle), sine = sin(angle);
    float a = x[at], b = x[at+1];
    x[at] = fma(-b,sine,a*cosine);
    x[at+1] = fma(a,sine,b*cosine);
}

// A lane keeps independent softmax state for two query heads while loading one cache slice.
template<ushort Dim, bool Paged = false, bool Shared = false>
inline void compact_half_pair(device const float *q, device const half *k, device const half *v,
    device float *out, constant KVAttention &p, threadgroup float *scratch,
    uint firstHead, uint qOffset, uint oOffset, uint firstKey, uint keysForChunks, uint keyLimit,
    ushort lane, ushort chunk, device const KVSlab *slabs = nullptr, device const uint *table = nullptr,
    SharedPrefix prefix = {}) {
    constexpr ushort lanesPerKey = Dim / 16;
    uint kvHead = firstHead / (p.heads / p.kvHeads);
    uint feature = (lane % lanesPerKey) * 16;
    uint per = (keysForChunks + p.chunks - 1) / p.chunks;
    uint start = firstKey + chunk * per;
    uint end = min(start + per, keyLimit);
    float4 query[2][4];
    #pragma clang loop unroll(full)
    for (ushort head = 0; head < 2; head++) {
        device const float *src = q + qOffset + head * Dim + feature;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) {
            query[head][i] = float4(src[4*i], src[4*i+1], src[4*i+2], src[4*i+3]);
        }
    }
    float peak[2] = {-INFINITY, -INFINITY}, mass[2] = {};
    float4 sums[2][4] = {};
    for (uint key = start + lane / lanesPerKey; key < end; key += 32 / lanesPerKey) {
        uint row = key;
        device const half *keySlab = k;
        device const half *valueSlab = v;
        if (Paged) {
            uint page = table[key >> 5];
            const device KVSlab &slab = slabs[page >> 16];
            keySlab = slab.keys;
            valueSlab = slab.values;
            row = slab_token(page, key);
        }
        uint at = (row * p.kvHeads + kvHead) * Dim + feature;
        device const half4 *keys = (device const half4 *)(keySlab + at);
        device const half4 *vals = (device const half4 *)(valueSlab + at);
        float4 k0 = float4(keys[0]), k1 = float4(keys[1]);
        float4 k2 = float4(keys[2]), k3 = float4(keys[3]);
        float4 values[4] = {float4(vals[0]), float4(vals[1]), float4(vals[2]), float4(vals[3])};
        #pragma clang loop unroll(full)
        for (ushort head = 0; head < 2; head++) {
            float score = dot(query[head][0], k0) + dot(query[head][1], k1) +
                          dot(query[head][2], k2) + dot(query[head][3], k3);
            #pragma clang loop unroll(full)
            for (ushort offset = 1; offset < lanesPerKey; offset <<= 1)
                score += simd_shuffle_xor(score, offset);
            score *= p.scale;
            float maximum = max(peak[head], score);
            float previous = exp(peak[head] - maximum), weight = exp(score - maximum);
            mass[head] = previous * mass[head] + weight;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 4; i++) sums[head][i] = previous * sums[head][i] + weight * values[i];
            peak[head] = maximum;
        }
    }
    threadgroup PartialAttention<Dim> *partials = (threadgroup PartialAttention<Dim> *)scratch;
    #pragma clang loop unroll(full)
    for (ushort head = 0; head < 2; head++) {
        publish_compact_partial<Dim, lanesPerKey>(partials[chunk*2+head], peak[head], mass[head], sums[head], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Two SIMD groups merge one head each. A single group merges both.
    for (uint head = chunk; head < 2; head += p.chunks)
        if (Shared && prefix.parts > 0)
            merge_compact_attention<Dim, 2, false, true>(out, p, partials + head, oOffset + head * Dim, lane, -INFINITY,
                {prefix.data, prefix.parts, prefix.rows, prefix.index + head});
        else
            merge_compact_attention<Dim, 2>(out, p, partials + head, oOffset + head * Dim, lane);
}

kernel void mha_compact_half_pair(device const float *q [[buffer(0)]],
    device const half *k [[buffer(1)]], device const half *v [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint head = group.x * 2;
    uint offset = (group.y * p.heads + head) * cacheHead;
    uint end = compact_key_limit(p, group.y);
    uint span = p.window == 0 ? p.keys : p.window;
    uint start = compact_window_start(p, group.y, span);
    uint covered = p.causal ? span : end - start;
    if (cacheHead == 128)
        compact_half_pair<128>(q, k, v, out, p, scratch, head, offset, offset, start, covered, end, lane, chunk);
    else
        compact_half_pair<256>(q, k, v, out, p, scratch, head, offset, offset, start, covered, end, lane, chunk);
}

kernel void mha_paged_half_pair(device const float *q [[buffer(0)]],
    device const KVSlab *slabs [[buffer(1)]], device const uint *tables [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    constant uint2 *sequences [[buffer(5)]], constant uint4 &strides [[buffer(6)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint2 state = sequences[group.y];
    uint head = group.x * 2;
    uint qOffset = group.y*strides.x + head*cacheHead;
    uint oOffset = (group.y*p.heads + head)*cacheHead;
    uint end = state.y + 1;
    uint start = strides.z == 0 ? 0 : end - min(end, strides.z);
    device const uint *table = tables + state.x*strides.y;
    if (cacheHead == 128)
        compact_half_pair<128, true>(q, nullptr, nullptr, out, p, scratch, head, qOffset, oOffset,
            start, end - start, end, lane, chunk, slabs, table);
    else
        compact_half_pair<256, true>(q, nullptr, nullptr, out, p, scratch, head, qOffset, oOffset,
            start, end - start, end, lane, chunk, slabs, table);
}

// Attend to each row's own keys and add the partial results of the keys that
// m2_flash_shared_prefix read for several rows. A row outside that group has
// no index and starts at its first key.
kernel void mha_paged_half_pair_tail(device const float *q [[buffer(0)]],
    device const KVSlab *slabs [[buffer(1)]], device const uint *tables [[buffer(2)]],
    device float *out [[buffer(3)]], constant KVAttention &p [[buffer(4)]],
    constant uint2 *sequences [[buffer(5)]], constant uint4 &strides [[buffer(6)]],
    device const float *partials [[buffer(7)]], constant uint2 *tails [[buffer(8)]],
    threadgroup float *scratch [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint2 state = sequences[group.y], tail = tails[group.y];
    uint head = group.x * 2;
    uint qOffset = group.y*strides.x + head*cacheHead;
    uint oOffset = (group.y*p.heads + head)*cacheHead;
    uint end = state.y + 1;
    device const uint *table = tables + state.x*strides.y;
    SharedPrefix prefix = {partials, tail.y == UINT_MAX ? 0 : strides.z, strides.w, tail.y * p.heads + head};
    if (cacheHead == 128)
        compact_half_pair<128, true, true>(q, nullptr, nullptr, out, p, scratch, head, qOffset, oOffset,
            tail.x, end - tail.x, end, lane, chunk, slabs, table, prefix);
    else
        compact_half_pair<256, true, true>(q, nullptr, nullptr, out, p, scratch, head, qOffset, oOffset,
            tail.x, end - tail.x, end, lane, chunk, slabs, table, prefix);
}
