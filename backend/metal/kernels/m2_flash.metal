constant bool largeFlashTile [[function_constant(3)]];
constant bool alignedFlashTile [[function_constant(4)]];
constant bool orderedFlashTile [[function_constant(5)]];
constant ushort flashHead [[function_constant(11)]];
constant bool q8FlashKV [[function_constant(13)]];
constant ushort cachedFlashGroup [[function_constant(18)]];
constant bool bandedFlash [[function_constant(22)]];
constant bool q4FlashValuesSet [[function_constant(27)]];
constant bool q4FlashValues = is_function_constant_defined(q4FlashValuesSet) && q4FlashValuesSet;

struct FlashShape {
    uint queries, keys, heads, kvHeads, parts;
    int causal;
    float scale;
    uint quantizedValues, queryStride, radius;
};

struct FlashKVSlab {
    device const half *keys;
    device const half *values;
};

// Square MHA prefill sums consecutive keys in groups of eight, then
// combines four group sums pairwise. Transpose the four float2 fragments
// between the four lanes of a row to reproduce that reduction in registers.
inline float ordered_flash_sum(thread float2 *weights, ushort lane) {
    #pragma clang fp reassociate(off)
    ushort column = (lane & 1) + (lane & 8) / 4;
    #pragma clang loop unroll(full)
    for (ushort bit = 1; bit <= 2; bit *= 2) {
        float2 next[4];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) {
            float2 peer = simd_shuffle_xor(weights[i ^ bit], bit == 1 ? 1 : 8);
            next[i] = ((column ^ i) & bit) ? peer : weights[i];
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; i++) weights[i] = next[i];
    }
    float sum = 0.f;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; i++) sum = (sum + weights[i].x) + weights[i].y;
    sum += simd_shuffle_xor(sum, 1);
    return sum + simd_shuffle_xor(sum, 8);
}

inline float4 flash_kv4(device const uchar *data, ulong index, uint quantizedValues) {
    if (q8FlashKV) {
        float4 quantized = float4(*(device const char4 *)(data + index));
        device const half *scales = (device const half *)(data + quantizedValues);
        return quantized * float(scales[index / 32]);
    }
    if (halfKV) return float4(*(device const half4 *)((device const half *)data + index));
    return *(device const float4 *)((device const float *)data + index);
}

inline float4 flash_stage_kv(device const uchar *data, ulong index, uint quantizedValues, threadgroup float *) {
    return flash_kv4(data, index, quantizedValues);
}

inline half4 flash_stage_kv(device const uchar *data, ulong index, uint, threadgroup half *) {
    if (!halfKV) return half4(*(device const float4 *)((device const float *)data + index));
    return *(device const half4 *)((device const half *)data + index);
}

template<bool Paged, bool Value, typename Cache>
inline vec<Cache, 4> flash_load_kv(device const uchar *data, uint token, uint width, uint feature,
    uint quantizedValues, threadgroup Cache *shared, device const FlashKVSlab *slabs, device const uint *table) {
    if (Paged) {
        // The page table packs the slab index above the 16-bit local page.
        uint page = table[token >> 5];
        const device FlashKVSlab &slab = slabs[page >> 16];
        device const half *plane = Value ? slab.values : slab.keys;
        if (Value && q4FlashValues) {
            // Pages of four-bit values hold 32 rows of codes, then a binary16
            // step and minimum per 32 values.
            device const uchar *bytes = (device const uchar *)plane + (page & 0xFFFFu) * 20 * width;
            uint at = (token & 31) * width + feature;
            uint word = *(device const uint *)(bytes + at / 8 * 4) >> (at & 4);
            float2 range = float2(((device const half2 *)(bytes + 16 * width))[at / 32]);
            return vec<Cache, 4>(float4(as_type<uchar4>(word & 0x0F0F0F0Fu)) * range.x + range.y);
        }
        if (q8FlashKV) {
            // Q8 pages hold 32 byte rows, then one binary16 scale per 32 bytes.
            device const uchar *bytes = (device const uchar *)plane + (page & 0xFFFFu) * 34 * width;
            uint at = (token & 31) * width + feature;
            float4 quantized = float4(*(device const char4 *)(bytes + at));
            return vec<Cache, 4>(quantized * float(((device const half *)(bytes + 32 * width))[at / 32]));
        }
        uint row = ((page & 0xFFFFu) << 5) | (token & 31);
        return vec<Cache, 4>(*(device const half4 *)(plane + row * width + feature));
    }
    return flash_stage_kv(data, ulong(token) * width + feature, quantizedValues, shared);
}

inline simdgroup_float8x8 flash_value_tile(threadgroup float *values, ushort stride, ushort2) {
    simdgroup_float8x8 tile;
    simdgroup_load(tile, values, stride);
    return tile;
}

inline simdgroup_float8x8 flash_value_tile(threadgroup half *values, ushort stride, ushort2 xy) {
    float2 pair = float2(*(threadgroup half2 *)(values + xy.x * stride + xy.y));
    simdgroup_float8x8 tile;
    tile.thread_elements()[0] = pair.x;
    tile.thread_elements()[1] = pair.y;
    return tile;
}

// Each SIMD group owns eight queries of one head. Groups that share a KV
// head can share its staged tile. K is transposed for Q*K^T; V subsequently
// reuses the storage. Wide F16 caches use contiguous 8x8 fragments so each
// lane reads a half2 without padding. Scores, softmax and accumulators are float32.
template <typename Cache, ushort dim, ushort Rows, ushort Keys, bool Ordered, bool Paged,
          ushort valueDim = dim, bool Stream = false, bool PackedRect = false, bool ExactLeadingQK = false, bool Mapped = false>
inline void flash_tile(device const float *q, device const uchar *k,
                       device const uchar *v, device float *out,
                       constant FlashShape &s, threadgroup Cache *shared,
                       uint3 group, ushort tid, ushort sg, ushort lane,
                       device const FlashKVSlab *slabs, device const uint *table, uint firstKey = 0, uint totalKeys = 0, device float2 *state = nullptr,
                       constant uint *rows = nullptr) {
    constexpr ushort strideK = Keys + 4, strideV = valueDim + 4;
    constexpr ushort threads = Rows * 4;
    ushort2 xy = fragment_position(lane);
    ushort reuse = max(ushort(1), cachedFlashGroup);
    ushort rowsPerHead = Rows / reuse, groupsPerHead = rowsPerHead / 8;
    uint head = group.x * reuse + sg / groupsPerHead;
    uint first = group.y * rowsPerHead;
    uint row = first + (sg % groupsPerHead) * 8 + xy.x;
    uint kvHead = head / (s.heads / s.kvHeads);
    uint keyWidth = s.kvHeads * dim, valueWidth = s.kvHeads * valueDim;
    simdgroup_float8x8 query[dim / 8], accum[valueDim / 8];
    const bool packed = PackedRect || cachedFlashGroup != 0;
    // Queries of different sequences need not be adjacent.
    uint source = Mapped && row < s.queries ? rows[row] : row;
    // The first 128 query features of this specialization have been
    // checked for exact half representation. The rotary band stays F32.
    simdgroup_half8x8 leadingQuery[16];
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < dim / 8; d++) {
        float2 pair = 0;
        if (alignedFlashTile || row < s.queries) {
            pair = *(device const float2 *)(q + ulong(source) * s.queryStride + head * dim + d * 8 + xy.y);
        }
        if (ExactLeadingQK && d < 16) {
            leadingQuery[d].thread_elements()[0] = half(pair.x);
            leadingQuery[d].thread_elements()[1] = half(pair.y);
        } else {
            query[d].thread_elements()[0] = pair.x;
            query[d].thread_elements()[1] = pair.y;
        }
    }
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < valueDim / 8; d++) {
        accum[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        if (Stream && firstKey && row < s.queries) {
            ulong index = (ulong(row) * s.heads + head) * valueDim + d * 8 + xy.y;
            float2 previous = *(device const float2 *)(out + index);
            accum[d].thread_elements()[0] = previous.x;
            accum[d].thread_elements()[1] = previous.y;
        }
    }

    uint prefix = (Stream ? totalKeys : s.keys) - s.queries;
    uint visible = s.causal ? prefix + min(first + rowsPerHead, s.queries) : s.keys;
    if (Stream) visible = min(s.keys, visible - min(visible, firstKey));
    uint blocks = (s.keys + Keys - 1) / Keys;
    uint begin = uint(ulong(blocks) * group.z / s.parts) * Keys;
    uint end = min(visible, uint(ulong(blocks) * (group.z + 1) / s.parts) * Keys);
    if (bandedFlash) {
        // Skip key tiles entirely outside the symmetric query band.
        begin = max(begin, (first - min(first, s.radius)) / Keys * Keys);
        end = min(end, first + rowsPerHead + s.radius);
    }
    float peak = -INFINITY, sum = 0.f;
    if (Stream && firstKey && row < s.queries) {
        float2 previous = state[ulong(row) * s.heads + head];
        peak = previous.x;
        sum = previous.y;
    }
    float scale = s.scale * (Ordered ? 1.f : 1.4426950408889634f); // log2(e)
    for (uint j0 = begin; j0 < end; j0 += Keys) {
        for (ushort e = tid; e < Keys * dim / 4; e += threads) {
            // Spread neighboring lanes over four key rows for the transpose.
            ushort t = packed ? (e / dim) * 4 + e % 4 : e / (dim / 4);
            ushort d = packed ? e / 4 % (dim / 4) * 4 : e % (dim / 4) * 4;
            vec<Cache, 4> keys = 0;
            if (alignedFlashTile || j0 + t < s.keys)
                keys = flash_load_kv<Paged, false>(k, j0 + t, keyWidth, kvHead * dim + d, s.quantizedValues, shared, slabs, table);
            ushort step = packed ? 8 : strideK;
            uint index = packed ? (d / 8 * (Keys / 8) + t / 8) * 64 + (d % 8) * 8 + t % 8 : d * strideK + t;
            shared[index] = keys.x;
            shared[index + step] = keys.y;
            shared[index + 2 * step] = keys.z;
            shared[index + 3 * step] = keys.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scores[Keys / 8];
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < Keys / 8; b++)
            scores[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < dim / 8; d++) {
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < Keys / 8; b++) {
                uint index = packed ? (d * (Keys / 8) + b) * 64 + xy.x * 8 + xy.y
                                    : (d * 8 + xy.x) * strideK + b * 8 + xy.y;
                float2 pair = float2(*(threadgroup vec<Cache, 2> *)(shared + index));
                if (ExactLeadingQK && d < 16) {
                    simdgroup_half8x8 keys;
                    keys.thread_elements()[0] = half(pair.x);
                    keys.thread_elements()[1] = half(pair.y);
                    simdgroup_multiply_accumulate(scores[b], leadingQuery[d], keys, scores[b]);
                } else {
                    simdgroup_float8x8 keys;
                    keys.thread_elements()[0] = pair.x;
                    keys.thread_elements()[1] = pair.y;
                    simdgroup_multiply_accumulate(scores[b], query[d], keys, scores[b]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = tid; e < Keys * valueDim / 4; e += threads) {
            ushort t = e / (valueDim / 4), d = (e % (valueDim / 4)) * 4;
            vec<Cache, 4> vals = 0;
            if (alignedFlashTile || j0 + t < s.keys)
                vals = flash_load_kv<Paged, true>(v, j0 + t, valueWidth, kvHead * valueDim + d, s.quantizedValues, shared, slabs, table);
            uint index = packed ? (t / 8 * (valueDim / 8) + d / 8) * 64 + (t % 8) * 8 + d % 8
                                : t * strideV + d;
            *(threadgroup vec<Cache, 4> *)(shared + index) = vals;
        }

        bool edge = (bandedFlash && (j0 + s.radius < first + rowsPerHead - 1 || j0 + Keys > first + s.radius + 1)) ||
                    (!alignedFlashTile && j0 + Keys > s.keys) || (s.causal && firstKey + j0 + Keys > prefix + first + 1);
        float next = peak;
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < Keys / 8; b++) {
            float2 val = float2(scores[b].thread_elements()[0], scores[b].thread_elements()[1]) * scale;
            if (edge) {
                uint j = j0 + b * 8 + xy.y;
                if (bandedFlash && abs(int(j) - int(row)) > s.radius) val.x = -INFINITY;
                if (bandedFlash && abs(int(j + 1) - int(row)) > s.radius) val.y = -INFINITY;
                if ((!alignedFlashTile && j >= s.keys) || (s.causal && firstKey + j > prefix + row)) val.x = -INFINITY;
                if ((!alignedFlashTile && j + 1 >= s.keys) || (s.causal && firstKey + j + 1 > prefix + row)) val.y = -INFINITY;
            }
            scores[b].thread_elements()[0] = val.x;
            scores[b].thread_elements()[1] = val.y;
            next = max(next, max(val.x, val.y));
        }
        // The four lanes for a fragment row differ in bits 0 and 3.
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float2 weights[Keys / 8];
        float tileSum = 0.f, origin = next == -INFINITY ? 0.f : next;
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < Keys / 8; b++) {
            float2 val = float2(scores[b].thread_elements()[0], scores[b].thread_elements()[1]);
            float2 weight = Ordered ? exp(val - origin) : fast::exp2(val - origin);
            scores[b].thread_elements()[0] = weight.x;
            scores[b].thread_elements()[1] = weight.y;
            if (Ordered) weights[b] = weight;
            else tileSum += weight.x + weight.y;
        }
        if (Ordered) {
            tileSum = ordered_flash_sum(weights, lane);
        } else {
            tileSum += simd_shuffle_xor(tileSum, 1);
            tileSum += simd_shuffle_xor(tileSum, 8);
        }
        float factor = next == -INFINITY ? 1.f : (Ordered ? exp(peak - next) : fast::exp2(peak - next));
        sum = fma(sum, factor, tileSum);
        peak = next;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < valueDim / 8; d++) {
            accum[d].thread_elements()[0] *= factor;
            accum[d].thread_elements()[1] *= factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < valueDim / 8; d++) {
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < Keys / 8; b++) {
                uint index = packed ? (b * (valueDim / 8) + d) * 64 : b * 8 * strideV + d * 8;
                simdgroup_float8x8 vals = flash_value_tile(shared + index, packed ? 8 : strideV, xy);
                simdgroup_multiply_accumulate(accum[d], scores[b], vals, accum[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (alignedFlashTile || row < s.queries) {
        ulong index = (ulong(group.z) * s.queries + row) * s.heads + head;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < valueDim / 8; d++) {
            float2 val = float2(accum[d].thread_elements()[0], accum[d].thread_elements()[1]);
            if (s.parts == 1 && (!Stream || firstKey + s.keys == totalKeys)) val = sum > 0.f ? val / sum : float2(0);
            *(device float2 *)(out + index * valueDim + d * 8 + xy.y) = val;
        }
        if (Stream && firstKey + s.keys < totalKeys && xy.y == 0) state[index] = float2(peak, sum);
        if (s.parts > 1 && xy.y == 0) {
            ulong count = ulong(s.parts) * s.queries * s.heads;
            *(device float2 *)(out + count * valueDim + index * 2) = float2(peak, sum);
        }
    }
}

template<bool Paged>
inline void flash_attention(device const float *q, device const uchar *k, device const uchar *v, device float *out,
    constant FlashShape &s, threadgroup float *shared, uint3 group, ushort tid, ushort sg, ushort lane,
    device const FlashKVSlab *slabs, device const uint *table) {
    if (cachedFlashGroup != 0) {
        threadgroup half *halfShared = (threadgroup half *)shared;
        if (flashHead == 256 && !largeFlashTile) flash_tile<half, 256, 32, 32, false, Paged>(q, k, v, out, s, halfShared, group, tid, sg, lane, slabs, table);
        else if (flashHead == 256) flash_tile<half, 256, 64, 64, false, Paged>(q, k, v, out, s, halfShared, group, tid, sg, lane, slabs, table);
        else flash_tile<half, 128, 64, 64, false, Paged>(q, k, v, out, s, halfShared, group, tid, sg, lane, slabs, table);
    } else if (flashHead == 192) {
        if (largeFlashTile) flash_tile<float, 192, 64, 32, false, Paged, 128>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 192, 32, 32, false, Paged, 128>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else if (flashHead == 72) {
        if (largeFlashTile) flash_tile<float, 72, 64, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 72, 32, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else if (flashHead == 96) {
        if (largeFlashTile) flash_tile<float, 96, 64, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 96, 32, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else if (flashHead == 128) {
        if (largeFlashTile) flash_tile<float, 128, 64, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 128, 32, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else if (flashHead == 256) {
        if (largeFlashTile) flash_tile<float, 256, 64, 16, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 256, 32, 16, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else if (orderedFlashTile) {
        if (largeFlashTile) flash_tile<float, 64, 64, 32, true, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 64, 32, 32, true, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    } else {
        if (largeFlashTile) flash_tile<float, 64, 64, 64, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
        else flash_tile<float, 64, 32, 32, false, Paged>(q, k, v, out, s, shared, group, tid, sg, lane, slabs, table);
    }
}

kernel void m2_flash_attention(device const float *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                               device const uchar *v [[buffer(2)]], device float *out [[buffer(3)]],
                               constant FlashShape &s [[buffer(4)]], threadgroup float *shared [[threadgroup(0)]],
                               uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    flash_attention<false>(q, k, v, out, s, shared, group, tid, sg, lane, nullptr, nullptr);
}

kernel void m2_flash_paged_attention(device const float *q [[buffer(0)]], device const FlashKVSlab *slabs [[buffer(1)]],
    device const uint *table [[buffer(2)]], device float *out [[buffer(3)]], constant FlashShape &s [[buffer(4)]],
    threadgroup float *shared [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    flash_attention<true>(q,nullptr,nullptr,out,s,shared,group,tid,sg,lane,slabs,table);
}

// Sequences with the same leading pages read these keys and values once.
// The partial results carry their softmax state for mha_paged_half_pair_tail.
kernel void m2_flash_shared_prefix(device const float *q [[buffer(0)]], device const FlashKVSlab *slabs [[buffer(1)]],
    device const uint *table [[buffer(2)]], device float *out [[buffer(3)]], constant FlashShape &s [[buffer(4)]],
    constant uint *rows [[buffer(5)]], threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    #define SHARED_PREFIX(DIM, ROWS, KEYS) \
        flash_tile<half, DIM, ROWS, KEYS, false, true, DIM, false, false, false, true>( \
            q, nullptr, nullptr, out, s, shared, group, tid, sg, lane, slabs, table, 0, 0, nullptr, rows)
    if (flashHead == 128) {
        if (largeFlashTile) SHARED_PREFIX(128, 64, 64);
        else SHARED_PREFIX(128, 32, 64);
    } else {
        if (largeFlashTile) SHARED_PREFIX(256, 64, 64);
        else SHARED_PREFIX(256, 32, 32);
    }
    #undef SHARED_PREFIX
}

// Four SIMD groups stage the reconstructed F16 cache and accumulate in F32.
kernel void m2_flash_rect_f16_prefill(device const float *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                                      device const uchar *v [[buffer(2)]], device float *out [[buffer(3)]],
                                      constant FlashShape &s [[buffer(4)]], threadgroup half *shared [[threadgroup(0)]],
                                      uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    flash_tile<half, 192, 32, 32, false, false, 128>(q, k, v, out, s, shared, group, tid, sg, lane, nullptr, nullptr);
}

// Classify a whole query tile once. Each subsequent pipeline reads the same
// flag and only the selected precision path writes that tile's output.
kernel void m2_rect_query_precision(device const float *q [[buffer(0)]], device uchar *flags [[buffer(1)]],
                                    constant FlashShape &s [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    uint first = group.y * 64;
    uint live = min(64u, s.queries - first);
    bool exact = true;
    for (uint i = tid; i < live * 32; i += 256) {
        uint row = first + i / 32;
        float4 x = *(device const float4 *)(q + ulong(row) * s.queryStride + group.x * 192 + (i % 32) * 4);
        exact = exact && all(abs(x) <= 65504.f) && all(float4(half4(x)) == x);
    }
    threadgroup uchar votes[8];
    bool fitted = simd_all(exact);
    if (lane == 0) votes[sg] = fitted;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        bool tileExact = true;
        for (ushort i = 0; i < 8; i++) tileExact = tileExact && votes[i];
        flags[group.y * s.heads + group.x] = tileExact;
    }
}

kernel void m2_flash_rect_fast_qk(device const float *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                                  device const uchar *v [[buffer(2)]], device float *out [[buffer(3)]],
                                  constant FlashShape &s [[buffer(4)]], device const uchar *flags [[buffer(5)]],
                                  threadgroup half *shared [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    if (!flags[group.y * s.heads + group.x]) return;
    flash_tile<half, 192, 64, 32, false, false, 128, false, true, true>(q, k, v, out, s, shared, group, tid, sg, lane, nullptr, nullptr);
}

kernel void m2_flash_rect_full_qk(device const float *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                                  device const uchar *v [[buffer(2)]], device float *out [[buffer(3)]],
                                  constant FlashShape &s [[buffer(4)]], device const uchar *flags [[buffer(5)]],
                                  threadgroup half *shared [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    uint flagRow = largeFlashTile ? group.y : group.y / 2;
    if (flags[flagRow * s.heads + group.x]) return;
    if (largeFlashTile)
        flash_tile<float, 192, 64, 32, false, false, 128>(q, k, v, out, s, (threadgroup float *)shared, group, tid, sg, lane, nullptr, nullptr);
    else
        flash_tile<half, 192, 32, 32, false, false, 128>(q, k, v, out, s, shared, group, tid, sg, lane, nullptr, nullptr);
}

// Keep each row's online softmax state across reconstructed cache tiles.
kernel void mla_stream_attention(device const float *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
                                 device const uchar *v [[buffer(2)]], device float *out [[buffer(3)]],
                                 constant FlashShape &s [[buffer(4)]], device float2 *state [[buffer(5)]],
                                 constant uint2 &range [[buffer(6)]], threadgroup half *shared [[threadgroup(0)]],
                                 uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    flash_tile<half, 192, 32, 32, false, false, 128, true>(q, k, v, out, s, shared, group, tid, sg, lane,
                                                           nullptr, nullptr, range.x, range.y, state);
}

// Attend to one key partition for up to eight reconstructed DeepSeek queries.
// Each SIMD group owns a partition. The transposed key fragment and the
// 128-wide value product stay in registers until the partial result is ready.
kernel void m2_flash_rect_short(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]],
                                device const half *v [[buffer(2)]], device float *out [[buffer(3)]],
                                constant FlashShape &s [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort keyDim = 192, valueDim = 128;
    uint part = group.x * 4 + sg, head = group.y;
    if (part >= s.parts) return;
    ushort2 xy = fragment_position(lane);
    uint row = xy.x, blocks = (s.keys + 7) / 8;
    uint begin = uint(ulong(blocks) * part / s.parts) * 8;
    uint end = min(s.keys, uint(ulong(blocks) * (part + 1) / s.parts) * 8);
    uint visible = s.keys - s.queries + row + 1;

    simdgroup_float8x8 query[keyDim / 8], accum[valueDim / 8];
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < keyDim / 8; d++) {
        float2 pair = 0;
        if (row < s.queries)
            pair = *(device const float2 *)(q + ulong(row) * s.queryStride + head * keyDim + d * 8 + xy.y);
        query[d].thread_elements()[0] = pair.x;
        query[d].thread_elements()[1] = pair.y;
    }
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < valueDim / 8; d++) accum[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    float peak = -INFINITY, mass = 0.f;
    float scale = s.scale * 1.4426950408889634f; // log2(e), also used by m2_flash_merge
    for (uint first = begin; first < end; first += 8) {
        auto scores = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        uint k0 = min(first + xy.y, s.keys - 1), k1 = min(first + xy.y + 1, s.keys - 1);
        ulong base0 = (ulong(k0) * s.heads + head) * keyDim + xy.x;
        ulong base1 = (ulong(k1) * s.heads + head) * keyDim + xy.x;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < keyDim / 8; d++) {
            simdgroup_float8x8 keys;
            keys.thread_elements()[0] = float(k[base0 + d * 8]);
            keys.thread_elements()[1] = float(k[base1 + d * 8]);
            simdgroup_multiply_accumulate(scores, query[d], keys, scores);
        }
        uint key = first + xy.y;
        float2 val = float2(scores.thread_elements()[0], scores.thread_elements()[1]) * scale;
        if (key >= visible || key >= end) val.x = -INFINITY;
        if (key + 1 >= visible || key + 1 >= end) val.y = -INFINITY;
        float next = max(peak, max(val.x, val.y));
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float2 prob = fast::exp2(val - (next == -INFINITY ? 0.f : next));
        float sum = prob.x + prob.y;
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        float retain = next == -INFINITY ? 1.f : fast::exp2(peak - next);
        mass = fma(mass, retain, sum);
        peak = next;
        scores.thread_elements()[0] = prob.x;
        scores.thread_elements()[1] = prob.y;

        uint token = min(first + xy.x, s.keys - 1);
        ulong base = (ulong(token) * s.heads + head) * valueDim + xy.y;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < valueDim / 8; d++) {
            float2 pair = float2(*(device const half2 *)(v + base + d * 8));
            simdgroup_float8x8 values;
            values.thread_elements()[0] = pair.x;
            values.thread_elements()[1] = pair.y;
            accum[d].thread_elements()[0] *= retain;
            accum[d].thread_elements()[1] *= retain;
            simdgroup_multiply_accumulate(accum[d], scores, values, accum[d]);
        }
    }
    if (row < s.queries) {
        ulong rows = ulong(s.queries) * s.heads, index = part * rows + row * s.heads + head;
        for (ushort d = 0; d < valueDim / 8; d++) {
            *(device float2 *)(out + index * valueDim + d * 8 + xy.y) =
                float2(accum[d].thread_elements()[0], accum[d].thread_elements()[1]);
        }
        if (xy.y == 0) *(device float2 *)(out + rows * s.parts * valueDim + index * 2) = float2(peak, mass);
    }
}

// Each key partition used its own softmax maximum. Bring the partial sums
// to the same exponent before combining and normalizing the output row.
kernel void m2_flash_merge(device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
                           constant FlashShape &s [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_threadgroup]]) {
    ulong rows = ulong(s.queries) * s.heads, row = ulong(group.y) * s.heads + group.x;
    device const float2 *stats = (device const float2 *)(parts + rows * s.parts * flashHead);
    float peak = -INFINITY, sum = 0.f;
    float4 val = 0;
    for (uint p = 0; p < s.parts; p++) peak = max(peak, stats[p * rows + row].x);
    for (uint p = 0; p < s.parts; p++) {
        ulong index = p * rows + row;
        float2 ms = stats[index];
        float f = ms.y > 0.f ? fast::exp2(ms.x - peak) : 0.f;
        val += *(device const float4 *)(parts + index * flashHead + lane * 4) * f;
        sum += ms.y * f;
    }
    *(device float4 *)(out + row * flashHead + lane * 4) = sum > 0.f ? val / sum : float4(0);
}
