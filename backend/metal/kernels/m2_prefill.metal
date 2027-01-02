constant ushort tokenTiles [[function_constant(0)]];
constant bool q6 [[function_constant(1)]];

struct Shape {
    uint tokens;
    uint inputs;
    uint outputs;
};

// Store the transposed activation tile in the order the matrix unit consumes.
// The last tile is zero-padded when the prompt ends inside an eight-token tile.
kernel void pack_prefill(device const float *x [[buffer(0)]],
                        device half2 *packed [[buffer(1)]],
                        constant Shape &s [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
    uint tiles = (s.tokens + 7) / 8;
    uint tile = id / 32;
    ushort2 pos = fragment_position(id % 32);
    uint k = 8 * (tile / tiles) + pos.x;
    uint m = 8 * (tile % tiles) + pos.y;
    packed[id] = half2(m < s.tokens ? x[m * s.inputs + k] : 0,
                       m + 1 < s.tokens ? x[(m + 1) * s.inputs + k] : 0);
}

// Paired activation tiles share a half4 load. Each pair has
// a full first tile, including when the final tile is partial.
kernel void pack_prefill_pair(device const float *x [[buffer(0)]],
    device half4 *packed [[buffer(1)]], constant Shape &s [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    ushort2 pos = fragment_position(id % 32);
    uint pairs = (s.tokens + 15) / 16;
    uint k = 8 * (id / 32 / pairs) + pos.x;
    uint m = 16 * ((id / 32) % pairs) + pos.y;
    packed[id] = half4(x[m * s.inputs + k], x[(m + 1) * s.inputs + k],
                       m + 8 < s.tokens ? x[(m + 8) * s.inputs + k] : 0,
                       m + 9 < s.tokens ? x[(m + 9) * s.inputs + k] : 0);
}

// A lane packs four consecutive input tiles for one eight-row token tile.
inline void pack_compact(device const float *x, device uint4 *packed, constant Shape &s, uint id, uint tiles) {
    ushort2 pos = fragment_position(id % 32);
    uint k = 32 * (id / 32 / tiles) + pos.x;
    uint m = 8 * ((id / 32) % tiles) + pos.y;
    uint4 values;
    #pragma clang loop unroll(full)
    for (ushort part = 0; part < 4; part++) {
        uint col = k + 8 * part;
        values[part] = as_type<uint>(half2(m < s.tokens ? x[m * s.inputs + col] : 0,
            m + 1 < s.tokens ? x[(m + 1) * s.inputs + col] : 0));
    }
    packed[id] = values;
}

// Match the host pack stride. Two slices need an even tile count.
// Larger packs round to whole 64-row slices. Loads and stores use live rows.
inline uint compact_tiles(uint rows) {
    if (rows > 128) return ((rows + 63) / 64) * 8;
    if (rows > 64) return ((rows + 15) / 16) * 2;
    return (rows + 7) / 8;
}

kernel void pack_prefill_compact(device const float *x [[buffer(0)]],
    device uint4 *packed [[buffer(1)]], constant Shape &s [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    pack_compact(x, packed, s, id, compact_tiles(s.tokens));
}

kernel void pack_prefill_tail(device const float *x [[buffer(0)]],
    device uint4 *packed [[buffer(1)]], constant Shape &s [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    uint rows = s.tokens % 8;
    uint tiles = s.tokens / 8;
    uint band, index;
    if (tiles >= 2) {
        // Store the short rows first so the full tiles can advance
        // together through contiguous bands without a padding tile.
        uint prefix = rows * (s.inputs / 8);
        if (id >= prefix) {
            pack_compact(x, packed + prefix, s, id - prefix, tiles);
            return;
        }
        band = id / (4 * rows);
        index = id % (4 * rows);
    } else {
        // One full tile is faster with its tail in the adjacent slot.
        if (id / 32 % 2 == 0) {
            pack_compact(x, packed, s, id, 2);
            return;
        }
        band = id / 64;
        index = id % 32;
        if (index >= 4 * rows) return;
    }
    uint start = (s.tokens - rows + index / 4) * s.inputs + 32 * band + 2 * (index % 4);
    uint4 row;
    #pragma clang loop unroll(full)
    for (ushort part = 0; part < 4; ++part) {
        uint col = start + 8 * part;
        row[part] = as_type<uint>(half2(x[col], x[col + 1]));
    }
    packed[id] = row;
}

// A SIMD fragment consumes a transposed [inner, token] activation tile.
kernel void pack_quant_projection(device const float *x [[buffer(0)]],
    device float2 *packed [[buffer(1)]], constant Shape &s [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]) {
    ushort2 pos = fragment_position(id.x % 32);
    uint k = 8 * (id.x / 32) + pos.x;
    uint token = 8 * id.y + pos.y;
    packed[ulong(id.y) * 4 * s.inputs + id.x] = float2(token < s.tokens ? x[token * s.inputs + k] : 0,
        token + 1 < s.tokens ? x[(token + 1) * s.inputs + k] : 0);
}

constant ushort q8GateBlocks [[function_constant(36)]];

// Qwen recurrent gates are narrow Q8_0 projections. Assign a SIMD
// group to each 8x8 output tile, keeping the expanded half-dot order.
kernel void q8_gate(device const half2 *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device float *out [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    uint row = group.x * 8 + pos.x;
    uint token = group.y * 8 + pos.y;
    const uint blocks = q8GateBlocks;
    uint tiles = (s.tokens + 7) / 8;
    device const uchar *w = weight + ulong(row) * blocks * 34;
    float2 sum = 0;
    for (uint b = 0; b < blocks; b++, w += 34) {
        float scale = float(*(device const half *)w);
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 4; part++) {
            half2 values = half2(float2(*(device const char2 *)(w + 2 + part * 8 + pos.y)) * scale);
            half2 input = x[((b * 4 + part) * tiles + group.y) * 32 + lane];
            simdgroup_half8x8 a, v;
            a.thread_elements()[0] = input.x;
            a.thread_elements()[1] = input.y;
            v.thread_elements()[0] = values.x;
            v.thread_elements()[1] = values.y;
            auto dot = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
            simdgroup_multiply_accumulate(dot, v, a, dot);
            sum += float2(dot.thread_elements()[0], dot.thread_elements()[1]);
        }
    }
    if (token < s.tokens) out[token * s.outputs + row] = float(half(sum.x));
    if (token + 1 < s.tokens) out[(token + 1) * s.outputs + row] = float(half(sum.y));
}

constant bool legacyQ4 [[function_constant(16)]];

// Wider batches use half operands and accumulate into float matrix fragments.
template<typename T, typename V, bool packedHalf>
inline void project_legacy_quant(device const V *x, device const uchar *weight, device float *out,
    constant Shape &s, uint group, ushort simd, ushort lane) {
    ushort2 pos = fragment_position(lane);
    uint row = (2 * group + simd) * 8 + pos.x;
    uint blocks = s.inputs / 32;
    uint blockBytes = legacyQ4 ? 18 : 34;
    device const uchar *w = weight + ulong(min(row, s.outputs-1)) * blocks * blockBytes;
    simdgroup_float8x8 sums[16];
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; ++t)
        sums[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint block = 0; block < blocks; block++, w += blockBytes) {
        float scale = float(*(device const half *)w);
        ushort2 nibbles;
        if (legacyQ4) {
            nibbles = ushort2(*(device const ushort *)(w + 2 + pos.y),
                              *(device const ushort *)(w + 10 + pos.y));
        }
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 4; part++) {
            simdgroup_matrix<T, 8, 8> left, right;
            V pair;
            if (legacyQ4) {
                ushort q = (nibbles[part % 2] >> (4 * (part / 2))) & 0x0f0f;
                pair = V((float2(q & 255, q >> 8) - 8.f) * scale);
            } else {
                pair = V(float2(*(device const char2 *)(w + 2 + part * 8 + pos.y)) * scale);
            }
            left.thread_elements()[0] = pair.x;
            left.thread_elements()[1] = pair.y;
            uint tile = 4 * block + part;
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < tokenTiles; ++t) {
                uint activation = packedHalf ? tile * tokenTiles + t : t * (s.inputs / 8) + tile;
                pair = x[activation * 32 + lane];
                right.thread_elements()[0] = pair.x;
                right.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(sums[t], left, right, sums[t]);
            }
        }
    }
    if (row >= s.outputs) return;
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; ++t) {
        uint token = 8 * t + pos.y;
        if (token < s.tokens)
            out[ulong(token) * s.outputs + row] = sums[t].thread_elements()[0];
        if (token + 1 < s.tokens)
            out[ulong(token + 1) * s.outputs + row] = sums[t].thread_elements()[1];
    }
}

kernel void legacy_projection_matrix(device const float2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    project_legacy_quant<float, float2, false>(x, weight, out, s, group, simd, lane);
}

kernel void legacy_projection_half_matrix(device const half2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    project_legacy_quant<half, half2, true>(x, weight, out, s, group, simd, lane);
}

// Two or three activation rows can share each unpack directly in the decode layout.
constant ushort legacyBatchRows [[function_constant(17)]];
kernel void q4_0_projection_batch(device const float *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]], device float *O [[buffer(2)]],
    constant int *P [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    int K=P[1], N=P[2], col=4*group.x+2*simd;
    if (col>=N) return;
    int blocks=K/32, offset=4*(lane%4);
    device const uchar *weights=W+ulong(col)*blocks*18;
    float2 sums[3]={};
    for (int block=lane/4; block<blocks; block+=8) {
        device const float4 *input=(device const float4*)(X+offset+block*32);
        #pragma clang loop unroll(full)
        for (int channel=0; channel<2; channel++) {
            if (col+channel>=N) break;
            device const uchar *w=weights+(channel*blocks+block)*18;
            float scale=*(device const half*)w;
            uchar4 packed=*(device const packed_uchar4*)(w+2+offset);
            float4 low=float4(packed&15)-8.0f, high=float4(packed>>4)-8.0f;
            #pragma clang loop unroll(full)
            for (ushort m=0;m<legacyBatchRows;m++) {
                device const float4 *x=input+m*(K/4);
                sums[m][channel]=fma(scale,dot(x[0],low)+dot(x[4],high),sums[m][channel]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort m=0;m<legacyBatchRows;m++) {
        float2 total=float2(simd_sum(sums[m].x),simd_sum(sums[m].y));
        if (lane==0) {
            O[ulong(m)*N+col]=total.x;
            if (col+1<N) O[ulong(m)*N+col+1]=total.y;
        }
    }
}

// A Q4_K superblock encodes eight pairs of six-bit scales and minima in 12 bytes.
inline float2 q4_scale_min(device const uchar *s, ushort band, float d, float dmin) {
    uint scale = band < 4 ? s[band] & 63 : (s[band + 4] & 15) | ((s[band - 4] >> 6) << 4);
    uint min = band < 4 ? s[band + 4] & 63 : (s[band + 4] >> 4) | ((s[band] >> 6) << 4);
    return float2(d * scale, dmin * min);
}

inline float2 q4_pair(device const uchar *block, float2 factors, ushort band, ushort offset) {
    ushort packed = *(device const ushort *)(block + 16 + 32 * (band / 2) + offset);
    ushort q = (packed >> (4 * (band % 2))) & 0x0f0f;
    return factors.x * float2(q & 255, q >> 8) - factors.y;
}

inline float2 unpack_q6_pair(ushort low, ushort high, ushort quarter, float scale, bool scaledBias = false) {
    // Decode both values with one word mask while keeping each result in its byte.
    ushort q = ((low >> (4 * (quarter / 2))) & 0x0f0f) | (((high >> (2 * quarter)) & 0x0303) << 4);
    // Two and three tiles can share the scaled bias across both bytes.
    // The half block scale times an int8 scale and a six-bit level fits
    // exactly in float32, as does scaling the bias by a power of two.
    if (scaledBias) return scale * float2(as_type<uchar2>(q)) - 32.f * scale;
    return scale * (float2(as_type<uchar2>(q)) - 32.f);
}

inline float2 q6_pair(device const uchar *block, float d, ushort band, ushort part, ushort offset) {
    ushort quarter = band % 4;
    ushort low = *(device const ushort *)(block + 64 * (band / 4) + 32 * (quarter % 2) + offset);
    ushort high = *(device const ushort *)(block + 128 + 32 * (band / 4) + offset);
    float scale = d * ((device const char *)(block + 192))[2 * band + part / 2];
    return unpack_q6_pair(low, high, quarter, scale);
}

constant ushort tailRows [[function_constant(25)]];

// Each uint4 contains four half pairs for one 32-channel band.
struct TailInputs {
    uint4 first, second;

    inline void accumulate(device const uint4 *packed, uint band, ushort column,
                           ushort part, ushort rows, half2 weight, thread float2 &sum) {
        if (part == 0) {
            uint offset = tokenTiles >= 3 ? band * 4 * rows : band * 64 + 32;
            uint index = offset + column / 2;
            first = packed[index];
            if (rows == 2) second = packed[index + 4];
        }
        sum.x += dot(float2(weight), float2(as_type<half2>(first[part])));
        if (rows == 2) sum.y += dot(float2(weight), float2(as_type<half2>(second[part])));
    }
};

// A row's four pairs belong to lanes differing in bits 0 and 3.
// All lanes must participate before the ragged output guard.
inline void store_tail(device float *out, constant Shape &s, float2 value, uint row, ushort column, ushort rows) {
    value += simd_shuffle_xor(value, 1);
    value += simd_shuffle_xor(value, 8);
    if (column == 0 && row < s.outputs) {
        out[ulong(s.tokens - rows) * s.outputs + row] = value.x;
        if (rows == 2) out[ulong(s.tokens - 1) * s.outputs + row] = value.y;
    }
}

constant ushort projectionQuant [[function_constant(15)]];
constant bool singleQ5 [[function_constant(24)]];

template<typename T, typename V, bool packedHalf>
inline void project_qk(device const V *x, device const uchar *weight, device float *out,
    constant Shape &s, uint group, ushort simd, ushort lane, uint start = 0) {
    ushort2 pos = fragment_position(lane);
    uint row = ((singleQ5 ? 1 : 2) * group + simd) * 8 + pos.x;
    uint blocks = s.inputs / 256;
    bool q6 = projectionQuant == 14;
    bool q5 = projectionQuant == 13;
    uint bytes = q6 ? 210 : q5 ? 176 : 144;
    device const uchar *block = weight + ulong(min(row, s.outputs-1)) * blocks * bytes;
    float2 extra = 0.f;
    simdgroup_float8x8 sums[8];
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; ++t)
        sums[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    // Each lane reads one vector per token tile for the four parts of a band.
    bool advance = q5 && packedHalf && tokenTiles >= 3;
    bool compact = singleQ5 || advance;
    uint prefix = tokenTiles == 3 ? tailRows * (s.inputs / 8) : 0;
    uint stride = tailRows ? 2 : tokenTiles;
    device const uint4 *packedInput = (device const uint4 *)x + prefix + lane;
    for (uint b = 0; b < blocks; ++b, block += bytes) {
        float d = *(device const half *)(block + (q6 ? 208 : 0));
        float dmin = q6 ? 0.f : float(*(device const half *)(block + 2));
        ushort highBits[4], lowBits[4];
        if (q5) {
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; ++part) {
                highBits[part] = *(device const ushort *)(block + 16 + part * 8 + pos.y);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort band = 0; band < 8; ++band) {
            uint4 inputs[8];
            TailInputs trailing;
            float2 factors = q6 ? float2(0) : q4_scale_min(block + 4, band, d, dmin);
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; ++part) {
                float2 values;
                if (q6) {
                    values = q6_pair(block, d, band, part, part * 8 + pos.y);
                } else if (q5) {
                    ushort offset = part * 8 + pos.y;
                    if ((band & 1) == 0) {
                        lowBits[part] = *(device const ushort *)(block + 48 + 32 * (band / 2) + offset);
                    }
                    ushort q = ((lowBits[part] >> (4 * (band % 2))) & 0x0f0f) |
                               (((highBits[part] >> band) & 0x0101) << 4);
                    float2 levels = singleQ5 ? float2(as_type<uchar2>(q)) : float2(q & 255, q >> 8);
                    values = factors.x * levels - factors.y;
                } else {
                    values = q4_pair(block, factors, band, part * 8 + pos.y);
                }
                simdgroup_matrix<T, 8, 8> w, a;
                w.thread_elements()[0] = T(values.x);
                w.thread_elements()[1] = T(values.y);
                uint tile = 32 * b + 4 * band + part;
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < tokenTiles; ++t) {
                    uint offset = packedHalf ? tile * tokenTiles + t : t * (s.inputs / 8) + tile;
                    if (tailRows && t == tokenTiles - 1) {
                        trailing.accumulate((device const uint4 *)x, b * 8 + band,
                                            pos.y, part, tailRows, half2(values), extra);
                        continue;
                    }
                    if (compact && part == 0)
                        inputs[t] = advance ? packedInput[(band * stride + t) * 32] :
                            ((device const uint4 *)x)[(tile / 4 * tokenTiles + t) * 32 + lane];
                    V activation = compact ? V(as_type<half2>(inputs[t][part])) : x[offset * 32 + lane];
                    a.thread_elements()[0] = activation.x;
                    a.thread_elements()[1] = activation.y;
                    simdgroup_multiply_accumulate(sums[t], w, a, sums[t]);
                }
            }
        }
        if (advance && b + 1 < blocks) packedInput += 8 * stride * 32;
    }
    if (tailRows) store_tail(out, s, extra, row, pos.y, tailRows);
    if (row >= s.outputs) return;
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; ++t) {
        if (tailRows && t == tokenTiles - 1) continue;
        uint token = start + 8 * t + pos.y;
        if (token < s.tokens)
            out[ulong(token) * s.outputs + row] = sums[t].thread_elements()[0];
        if (token + 1 < s.tokens)
            out[ulong(token + 1) * s.outputs + row] = sums[t].thread_elements()[1];
    }
}

kernel void qk_projection_matrix(device const float2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    project_qk<float, float2, false>(x, weight, out, s, group, simd, lane);
}

// Keep the one-tile kernel independent of the extra indexing used by
// multi-tile prompts. Each packed input tile contains eight float rows.
kernel void qk_projection_grid(device const float2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint start = group.y * 8;
    project_qk<float, float2, false>(x + ulong(start) * s.inputs / 2, weight, out, s, group.x, simd, lane, start);
}

kernel void qk_projection_half_matrix(device const half2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    project_qk<half, half2, true>(x, weight, out, s, group, simd, lane);
}

constant bool raggedPrefill [[function_constant(14)]];
constant ushort shortPrefillStripe [[function_constant(20)]];
constant bool floatPrefillSum [[function_constant(21)]];
constant ushort prefillSliceTiles [[function_constant(23)]];
// MLX affine 4-bit weights (goai type 1000) in place of Q4_K. A row holds its
// K/2 code bytes, then one (scale, bias) bfloat16 pair per 64-value group (the
// Metal layout of mlx4RowLayout), 144 bytes per 256 inputs as for Q4_K.
// Pipelines that do not set the constant keep Q4_K.
constant bool mlx4PrefillValue [[function_constant(28)]];
constant bool mlx4Prefill = is_function_constant_defined(mlx4PrefillValue) && mlx4PrefillValue;

// GGUF IQ4_XS weights (type 23) in place of Q4_K, in their file layout: 136
// bytes per 256 inputs (half d, the high and low scale bits, then 16 code
// bytes per 32-input band, the band's last 16 inputs in the high nibbles).
// Each code selects one of 16 nonlinear levels scaled by d * (scale - 32).
constant bool iq4xsPrefillValue [[function_constant(29)]];
constant bool iq4xsPrefill = is_function_constant_defined(iq4xsPrefillValue) && iq4xsPrefillValue;
// GGUF IQ4_NL weights (type 20) use the same levels with one binary16 scale per
// 32-input block of 18 bytes, so eight blocks span 256 inputs in 144 bytes.
constant bool iq4nlPrefillValue [[function_constant(30)]];
constant bool iq4nlPrefill = is_function_constant_defined(iq4nlPrefillValue) && iq4nlPrefillValue;
constant bool iq4Prefill = iq4xsPrefill || iq4nlPrefill;
// GGUF Q4_1 weights (type 3): 20-byte blocks of 32 inputs, a binary16 scale d
// and minimum m, then 16 code bytes laid out as in IQ4_NL; each weight is
// d * code + m. Eight blocks span 256 inputs in 160 bytes.
constant bool q41PrefillValue [[function_constant(32)]];
constant bool q41Prefill = is_function_constant_defined(q41PrefillValue) && q41PrefillValue;
// GGUF Q2_K (10) or Q3_K (11) weights in their file layout, 84 or 110 bytes per
// 256 inputs: 2-bit codes in four bit planes of 32 bytes per 128 inputs, one
// scale per 16 inputs, and for Q3_K a high-bit mask that subtracts 4 when clear.
constant ushort lowKPrefillValue [[function_constant(31)]];
constant ushort lowKPrefill = is_function_constant_defined(lowKPrefillValue) ? lowKPrefillValue : 0;
// GGUF IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21) or IQ2_S (22)
// weights in their file layout. Each group of eight inputs indexes signed
// quartets of the model's grid, bound as uchar4 entries at buffer 4. IQ1_S
// (19) and IQ1_M (29) index eight packed 2-bit ternary codes per ushort of
// their grid instead, offset by a per-group bias.
constant ushort gridPrefillValue [[function_constant(33)]];
constant ushort gridPrefill = is_function_constant_defined(gridPrefillValue) ? gridPrefillValue : 0;
constant bool gridPrefillOn = gridPrefill != 0;
constant uint gridBlockBytes = gridPrefill == 16 ? 66 : gridPrefill == 17 ? 74 :
    gridPrefill == 18 ? 98 : gridPrefill == 21 ? 110 : gridPrefill == 22 ? 82 :
    gridPrefill == 19 ? 50 : 56;
constant bool ternaryPrefill = gridPrefill == 19 || gridPrefill == 29;
// GGUF Q5_K weights in their file layout, 176 bytes per 256 inputs: the
// Q4_K header and nibbles, with the fifth bit of input i of band b at bit b
// of byte 16 + i.
constant bool q5kPrefillValue [[function_constant(34)]];
constant bool q5kPrefill = is_function_constant_defined(q5kPrefillValue) && q5kPrefillValue;
// GGUF Q5_0 (6) or Q5_1 (7) weights in their file layout, 22 or 24 bytes per
// 32 inputs: a half scale (and for Q5_1 a half minimum), a 32-bit mask of
// fifth bits, then the IQ4_NL nibble layout. Q4_0 (2) has the scale and
// nibbles only, 18 bytes per 32 inputs.
constant ushort q5PrefillValue [[function_constant(35)]];
constant ushort q5Prefill = is_function_constant_defined(q5PrefillValue) ? q5PrefillValue : 0;
// Formats other than Q4_K that the Q6_K-less template decodes.
constant bool legacyQ5 = q5Prefill == 6 || q5Prefill == 7;
constant bool otherPrefill = mlx4Prefill || iq4Prefill || q41Prefill || lowKPrefill != 0 || gridPrefillOn || q5kPrefill ||
                             q5Prefill != 0;
constant float iq4xsLevels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct GridBand {
    float d;
    uint packed, scale, high;
};

// The band header of a signed-grid block, as read_band in iq_grid.metal.
inline GridBand grid_band(device const uchar *w, uint band) {
    GridBand b = {};
    if (gridPrefill == 29) {
        // IQ1_M stores the half-precision scale across four high nibbles.
        uint2 scales = *(device const uint2 *)(w + 48);
        uint halfBits = ((scales.x >> 12) & 0x000f) | ((scales.x >> 24) & 0x00f0) |
                        ((scales.y >> 4) & 0x0f00) | ((scales.y >> 16) & 0xf000);
        b.d = float(as_type<half>(ushort(halfBits)));
        b.scale = scales[band / 4] >> (16 * ((band / 2) % 2) + 6 * (band % 2));
        b.high = *(device const ushort *)(w + 32 + 2 * band);
        return b;
    }
    b.d = float(*(device const half *)w);
    if (gridPrefill == 19) {
        b.high = *(device const ushort *)(w + 34 + 2 * band);
        b.scale = (b.high >> 12) & 7;
        return b;
    }
    if (gridPrefill == 16 || gridPrefill == 18) {
        device const uchar *p = w + (gridPrefill == 16 ? 6 + 8 * band : 66 + 4 * band);
        b.packed = uint(*(device const ushort *)p) | (uint(*(device const ushort *)(p + 2)) << 16);
        b.scale = b.packed >> 28;
    } else if (gridPrefill == 21) {
        b.high = w[66 + band];
        b.scale = (w[106 + band / 2] >> (4 * (band % 2))) & 15;
    } else {
        b.scale = w[(gridPrefill == 17 ? 66 : 74) + band];
        if (gridPrefill == 22) b.high = w[66 + band];
    }
    return b;
}

inline uint grid_parity_signs(uint bits) {
    return bits | ((popcount(bits) & 1u) << 7);
}

// The grid entries of the low and high quartet of group j and its eight sign bits.
inline uint3 grid_group(device const uchar *w, GridBand b, uint band, ushort j) {
    if (gridPrefill == 18 || gridPrefill == 21) {
        uint code = *(device const ushort *)(w + 2 + 8 * band + 2 * j);
        if (gridPrefill == 18)
            return uint3(code & 255, code >> 8, grid_parity_signs((b.packed >> (7 * j)) & 127));
        uint lo = (code & 255) | (((b.high >> (2 * j)) & 1) << 8);
        uint hi = (code >> 8) | (((b.high >> (2 * j + 1)) & 1) << 8);
        return uint3(lo, hi, w[74 + 4 * band + j]);
    }
    uint index, signs;
    if (gridPrefill == 16) {
        index = w[2 + 8 * band + j];
        signs = grid_parity_signs((b.packed >> (7 * j)) & 127);
    } else if (gridPrefill == 17) {
        uint code = *(device const ushort *)(w + 2 + 8 * band + 2 * j);
        index = code & 511;
        signs = grid_parity_signs(code >> 9);
    } else {
        index = w[2 + 4 * band + j] | (((b.high >> (2 * j)) & 3) << 8);
        signs = w[34 + 4 * band + j];
    }
    return uint3(2 * index, 2 * index + 1, signs);
}

// The grid index, scale factor and bias of ternary group j, as ternary_group
// in iq_grid.metal: the packed codes are biased by one plus or minus 1/8.
inline float3 grid_ternary(device const uchar *w, GridBand b, uint band, ushort j) {
    uint nibble = b.high >> (j * (gridPrefill == 19 ? 3 : 4));
    uint index = w[(gridPrefill == 19 ? 2 : 0) + 4 * band + j] | ((nibble & 7) << 8);
    bool negative = gridPrefill == 19 ? (b.high & 0x8000) != 0 : (nibble & 8) != 0;
    uint factor = gridPrefill == 19 ? b.scale : (b.scale >> (3 * (j / 2))) & 7;
    return float3(index, 1 + 2 * factor, negative ? 1.125f : 0.875f);
}

// The scales of the band's first and last 16 inputs.
inline float2 grid_scales(uint scale) {
    if (gridPrefill == 16 || gridPrefill == 18)
        return float2((0.5f + float(scale)) * (gridPrefill == 16 ? 0.25f : 0.5f));
    if (gridPrefill == 21) return float2(1 + 2 * float(scale));
    return 0.25f * (float2(0.5f) + float2(scale & 15, scale >> 4));
}

// Each lane selects two adjacent entries from a group of eight.
// Keep the product in float until the caller chooses its operand type.
inline float2 grid_pair(device const uchar *block, device const uchar4 *grid,
                        uint band, ushort part, ushort e) {
    const GridBand gb = grid_band(block, band);
    if (ternaryPrefill) {
        const float3 g = grid_ternary(block, gb, band, part);
        const uint codes = ((device const ushort *)grid)[uint(g.x)] >> (2 * e);
        const float2 v = float2(codes & 3, (codes >> 2) & 3) - g.z;
        return gb.d * g.y * v;
    }
    const uint3 g = grid_group(block, gb, band, part);
    const uchar4 entry = grid[e < 4 ? g.x : g.y];
    const uint signs = g.z >> e;
    float2 v = e % 4 ? float2(entry.z, entry.w) : float2(entry.x, entry.y);
    v = select(v, -v, bool2(signs & 1, signs & 2));
    return gb.d * grid_scales(gb.scale)[part / 2] * v;
}

inline float2 mlx4_prefill_params(device const uchar *row, uint inputs, uint group) {
    const uint pair = *(device const uint *)(row + inputs / 2 + 4 * group);
    return float2(as_type<float>(pair << 16), as_type<float>(pair & 0xffff0000u));
}

// Two adjacent weights from a 32-input band. Each half of the band
// has its own scale. Only the half-precision caller rounds the result.
inline float2 low_k_pair(device const uchar *block, uint band, uint part, ushort laneOffset) {
    const bool q2 = lowKPrefill == 10;
    const uint si = 2 * band + part / 2, input = 8 * part + laneOffset;
    const float scale0 = *(device const half *)(block + (q2 ? 80 : 108));
    float scale, minimum = 0.f;
    if (q2) {
        const uchar packed = block[si];
        scale = scale0 * (packed & 15);
        minimum = float(*(device const half *)(block + 82)) * (packed >> 4);
    } else {
        const uint low = (block[96 + si % 8] >> (4 * (si / 8))) & 15;
        const uint high = (block[104 + si % 4] >> (2 * (si / 4))) & 3;
        scale = scale0 * float(int(low | (high << 4)) - 32);
    }
    const ushort q = *(device const ushort *)(block + (q2 ? 16 : 32) + 32 * (band / 4) + input) >> (2 * (band % 4));
    float2 v = float2(q & 3, (q >> 8) & 3);
    if (!q2) {
        const ushort h = *(device const ushort *)(block + input) >> band;
        v -= float2((h & 1) ? 0 : 4, (h & 0x100) ? 0 : 4);
    }
    return scale * v - minimum;
}

// One MLX4 group spans two 32-input bands. After the first eight
// tokens, trailingRows selects two to four dots or a second tile (0).
// Keep three- and four-row accumulators distinct so the three-row
// specialization never carries a fourth lane through the inner loop.
template<ushort trailingRows>
inline void project_mlx4_tiles(device const half2 *x, device const uchar *weight,
                             device float *out, constant Shape &s, uint row,
                             ushort lane, ushort column) {
    auto total = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    auto high = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    float2 extra = 0.f;
    float3 triple = 0.f;
    float4 quad = 0.f;
    device const uint *parameters = (device const uint *)(weight + s.inputs / 2);
    device const uchar *codes = weight + column / 2;
    // Each 32-input band starts with 32 matrix vectors. Trailing rows
    // occupy four vectors each in the adjacent slot.
    device const uint4 *matrix = (device const uint4 *)x + lane;
    device const uint4 *tails = (device const uint4 *)x + column / 2;
    const uint groups = s.inputs / 64;
    #pragma clang loop unroll_count(1)
    for (uint group = 0; group < groups; group++) {
        uint p = parameters[group];
        float scale = as_type<float>(p << 16);
        float bias = as_type<float>(p & 0xffff0000u);
        #pragma clang loop unroll(full)
        for (ushort band = 0; band < 2; band++) {
            uint4 full = matrix[(trailingRows >= 3 ? 128 * group : 0) + 64 * band];
            uint4 x0, x1, x2, x3;
            if (trailingRows >= 3) {
                x0 = tails[64 * band + 32];
                x1 = tails[64 * band + 36];
                x2 = tails[64 * band + 40];
                if (trailingRows == 4) x3 = tails[64 * band + 44];
            }
            uint4 second;
            if (trailingRows == 0) second = matrix[64 * band + 32];
            TailInputs trailing;
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; part++) {
                uchar q = codes[16 * band + 4 * part];
                float2 levels(q & 15, float(q & 240) * 0.0625f);
                half2 pair = half2(scale * levels + bias);
                half2 input = as_type<half2>(full[part]);
                simdgroup_half8x8 w, a;
                w.thread_elements()[0] = pair.x;
                w.thread_elements()[1] = pair.y;
                a.thread_elements()[0] = input.x;
                a.thread_elements()[1] = input.y;
                if (trailingRows == 0) {
                    half2 value = as_type<half2>(second[part]);
                    simdgroup_half8x8 right;
                    right.thread_elements()[0] = value.x;
                    right.thread_elements()[1] = value.y;
                    simdgroup_multiply_accumulate(high, w, right, high);
                } else if (trailingRows >= 3) {
                    half2 u = as_type<half2>(x0[part]);
                    half2 v = as_type<half2>(x1[part]);
                    half2 z = as_type<half2>(x2[part]);
                    if (trailingRows == 3) {
                        triple = fma(float3(float(pair.x)), float3(u.x, v.x, z.x), triple);
                        triple = fma(float3(float(pair.y)), float3(u.y, v.y, z.y), triple);
                    } else {
                        half2 t = as_type<half2>(x3[part]);
                        quad = fma(float4(float(pair.x)), float4(u.x, v.x, z.x, t.x), quad);
                        quad = fma(float4(float(pair.y)), float4(u.y, v.y, z.y, t.y), quad);
                    }
                } else {
                    trailing.accumulate(tails, band, 0, part, 2, pair, extra);
                }
                simdgroup_multiply_accumulate(total, w, a, total);
            }
        }
        if (group + 1 < groups) {
            if (trailingRows < 3) matrix += 128;
            tails += 128;
            codes += 32;
        }
    }
    if (trailingRows >= 3) {
        float4 dots = trailingRows == 3 ? float4(triple, 0.f) : quad;
        dots += simd_shuffle_xor(dots, 1);
        dots += simd_shuffle_xor(dots, 8);
        if (column == 0) {
            out[8ul * s.outputs + row] = dots.x;
            out[9ul * s.outputs + row] = dots.y;
            out[10ul * s.outputs + row] = dots.z;
            if (trailingRows == 4) out[11ul * s.outputs + row] = dots.w;
        }
    } else if (trailingRows == 0) {
        if (column + 8 < s.tokens) out[ulong(column + 8) * s.outputs + row] = high.thread_elements()[0];
        if (column + 9 < s.tokens) out[ulong(column + 9) * s.outputs + row] = high.thread_elements()[1];
    } else {
        store_tail(out, s, extra, row, column, 2);
    }
    if (row < s.outputs) {
        out[ulong(column) * s.outputs + row] = total.thread_elements()[0];
        out[ulong(column + 1) * s.outputs + row] = total.thread_elements()[1];
    }
}

// Two adjacent codes share a nibble position and have adjacent fifth
// bits in the mask. Read one mask word per 16 inputs, even for Q5_0
// blocks whose 22-byte stride gives only two-byte alignment.
inline float2 legacy_q5_pair(device const uchar *block, float2 params, ushort part, ushort offset) {
    const bool affine = q5Prefill == 7;
    device const ushort *mask = (device const ushort *)(block + (affine ? 4 : 2));
    const uint high = uint(mask[part / 2]) >> (8 * (part % 2) + offset);
    ushort q = *(device const ushort *)(block + (affine ? 8 : 6) + 8 * (part % 2) + offset);
    q >>= 4 * (part / 2);
    const float2 v = float2((q & 15) | ((high & 1) << 4), ((q >> 8) & 15) | ((high & 2) << 3));
    return affine ? params.x * v + params.y : params.x * (v - 16);
}

// Each group processes one slice of the packed activation buffer.
// The smaller Q/K/V segments share one dispatch and reuse each decoded weight across the batch.
template<bool sixBit>
inline void project_tile(device const half2 *x, device const uchar *weights,
                         device float *out, constant Shape &s, uint outputRow,
                         uint weightRow, uint firstTile, ushort lane, ushort tiles, bool ragged = false, bool wideSum = false, ushort tail = 0,
                         device const uchar4 *grid = nullptr) {
    ushort2 pos = fragment_position(lane);
    uint row = outputRow + pos.x;
    bool compact = wideSum && (tokenTiles <= 3 || tiles >= 4);
    bool paired = wideSum && !compact;
    bool reuseQ6High = sixBit && (tokenTiles == 1 || tokenTiles == 4 || compact);
    const ushort bands = legacyQ5 ? 2 : 8;
    uint blocks = s.inputs / (32 * bands);
    uint bytes = sixBit ? 210 : q5kPrefill ? 176 : q5Prefill == 6 ? 22 * bands : q5Prefill == 7 ? 24 * bands : q5Prefill == 2 ? 144 : iq4xsPrefill ? 136 : q41Prefill ? 160 : gridPrefillOn ? gridBlockBytes : lowKPrefill == 10 ? 84 : lowKPrefill == 11 ? 110 : 144;
    uint sourceRow = ragged ? min(row, s.outputs-1) : weightRow + pos.x;
    device const uchar *block = weights + ulong(sourceRow) * blocks * bytes;
    // MLX4 rows hold all codes before the group parameters; see mlx4Prefill.
    device const uchar *mlx4Row = block;
    // MLX4 can start its independent tail dot before the matrix multiply
    // even with just one full tile. Other formats keep their previous order.
    bool mlxTail = mlx4Prefill && tokenTiles == 2 && tail != 0;
    if (mlx4Prefill && tokenTiles == 2 && wideSum && !ragged && tail != 1) {
        switch (tail) {
            case 2: project_mlx4_tiles<2>(x, mlx4Row, out, s, row, lane, pos.y); break;
            case 3: project_mlx4_tiles<3>(x, mlx4Row, out, s, row, lane, pos.y); break;
            case 4: project_mlx4_tiles<4>(x, mlx4Row, out, s, row, lane, pos.y); break;
            default: project_mlx4_tiles<0>(x, mlx4Row, out, s, row, lane, pos.y); break;
        }
        return;
    }
    bool tailFirst = (tail && tokenTiles >= 3) || mlxTail;
    ushort matrixTiles = tiles - (tail != 0);
    float2 extra = 0.f;
    simdgroup_float8x8 sum[8];
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < matrixTiles; t++)
        sum[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    // Compact slices read one vector per token tile and band. Advance
    // through one block at a time, including two-band Q5 blocks.
    bool advance = compact && (tiles >= 3 || mlxTail);
    uint prefix = tokenTiles >= 3 ? tail * (s.inputs / 8) : 0;
    // Shared slices advance by the full padded stride between bands.
    uint stride = tail && tokenTiles >= 3 ? tokenTiles - 1 : tokenTiles;
    if (tokenTiles >= 6 && s.tokens > 128) stride = compact_tiles(s.tokens);
    device const uint4 *packedInput = (device const uint4 *)x + prefix + lane;
    // Fold the MLX lane's pair offset into the base once per output tile.
    device const uint4 *tailBase = (device const uint4 *)x + (mlxTail ? pos.y / 2 : 0);
    for (uint b = 0; b < blocks; b++, block += bytes) {
        float d = *(device const half *)(block + (sixBit ? 208 : 0));
        float dmin = sixBit ? 0 : float(*(device const half *)(block + 2));
        // A trailing dot product leaves less room for scalar loads.
        // Unpack the eight Q4_K scales and minima four bands at a time.
        uint2 scales, minima;
        if (!sixBit && !otherPrefill && tailFirst) {
            device const uint *header = (device const uint *)block;
            uint lo = header[1], minLo = header[2], nibbles = header[3];
            // Bands 4–7 take the top two bits of bands 0–3 and a nibble.
            scales = uint2(lo & 0x3f3f3f3f, ((lo >> 2) & 0x30303030) | (nibbles & 0x0f0f0f0f));
            minima = uint2(minLo & 0x3f3f3f3f, ((minLo >> 2) & 0x30303030) | ((nibbles >> 4) & 0x0f0f0f0f));
        }
        ushort highBits[4];
        #pragma clang loop unroll(full)
        for (ushort bandPair = 0; bandPair < bands / 2; bandPair++) {
            // Four neighboring Q6_K bands share the same high-bit words.
            if (reuseQ6High && bandPair % 2 == 0) {
                #pragma clang loop unroll(full)
                for (ushort part = 0; part < 4; part++) {
                    ushort offset = 8 * part + pos.y;
                    highBits[part] = *(device const ushort *)(block + 128 + 32 * (bandPair / 2) + offset);
                }
            }
            // Consecutive Q4_K bands share the low and high nibbles of these words.
            ushort packed[4];
            if (!sixBit && !otherPrefill) {
                #pragma clang loop unroll(full)
                for (ushort part = 0; part < 4; part++) {
                    packed[part] = *(device const ushort *)(block + 16 + 32 * bandPair + 8 * part + pos.y);
                }
            }
            #pragma clang loop unroll(full)
            for (ushort nibble = 0; nibble < 2; nibble++) {
                ushort band = 2 * bandPair + nibble;
                float2 params = float2(0);
                if (mlx4Prefill) {
                    // Two bands of 32 inputs share one group's scale and bias.
                    params = mlx4_prefill_params(mlx4Row, s.inputs, 4 * b + band / 2);
                } else if (iq4nlPrefill) {
                    params.x = *(device const half *)(block + 18 * band);
                } else if (q41Prefill) {
                    params = float2(*(device const half2 *)(block + 20 * band));
                } else if (gridPrefillOn) {
                    // Set per part below from the band header.
                } else if (iq4xsPrefill) {
                    uint high = (*(device const ushort *)(block + 2) >> (2 * band)) & 3;
                    uint low = (block[4 + band / 2] >> (4 * (band % 2))) & 15;
                    params.x = d * float(int(low | (high << 4)) - 32);
                } else if (lowKPrefill) {
                    // Set per part below: each 16 inputs have their own scale.
                } else if (q5kPrefill) {
                    params = q4_scale_min(block + 4, band, d, dmin);
                } else if (q5Prefill == 6 || q5Prefill == 2) {
                    params.x = *(device const half *)(block + (q5Prefill == 2 ? 18 : 22) * band);
                } else if (q5Prefill == 7) {
                    params = float2(*(device const half2 *)(block + 24 * band));
                } else if (!sixBit && tailFirst) {
                    params = float2(d * as_type<uchar4>(scales[band / 4])[band % 4],
                                    dmin * as_type<uchar4>(minima[band / 4])[band % 4]);
                } else if (!sixBit) {
                    params = q4_scale_min(block + 4, band, d, dmin);
                }
                // Keep both high nibbles in place. Scaling the band once
                // by 2^-4 saves a shift for each of its four word pairs.
                if (!sixBit && !otherPrefill && nibble) params.x *= 0.0625f;
                uint4 inputs[8];
                TailInputs trailing;
                #pragma clang loop unroll(full)
                for (ushort part = 0; part < 4; part++) {
                    half2 pair;
                    if (reuseQ6High) {
                        ushort low = *(device const ushort *)(block + 64 * (bandPair / 2) + 32 * nibble + 8 * part + pos.y);
                        // Read both 16-value scales together on three tiles or a two-row tail.
                        // Scalar loads are faster on one trailing row after the first tile.
                        float scale = d * (tokenTiles == 3 || tail == 2 ?
                            ((device const char2 *)(block + 192))[band][part / 2] :
                            ((device const char *)(block + 192))[2 * band + part / 2]);
                        pair = half2(unpack_q6_pair(low, highBits[part], band % 4, scale,
                                                    tokenTiles == 2 || tokenTiles == 3));
                    } else if (sixBit) {
                        pair = half2(q6_pair(block, d, band, part, 8 * part + pos.y));
                    } else if (mlx4Prefill) {
                        // The lane's two neighboring inputs share one code byte,
                        // the even input in the low nibble.
                        uchar q = mlx4Row[128 * b + 32 * (band / 2) + 16 * (band % 2) + (8 * part + pos.y) / 2];
                        pair = half2(params.x * float2(q & 15, q >> 4) + params.y);
                    } else if (lowKPrefill) {
                        pair = half2(low_k_pair(block, band, part, pos.y));
                    } else if (q5kPrefill) {
                        // The lane's two inputs are adjacent bytes of the band's
                        // nibbles and of the fifth-bit plane.
                        const ushort input = 8 * part + pos.y;
                        const ushort q = *(device const ushort *)(block + 48 + 32 * bandPair + input) >> (4 * nibble);
                        const ushort h = *(device const ushort *)(block + 16 + input) >> band;
                        const float2 v = float2((q & 15) | ((h & 1) << 4), ((q >> 8) & 15) | (((h >> 8) & 1) << 4));
                        pair = half2(params.x * v - params.y);
                    } else if (q5Prefill == 2) {
                        ushort q = *(device const ushort *)(block + 18 * band + 2 + 8 * (part % 2) + pos.y);
                        q >>= 4 * (part / 2);
                        pair = half2(params.x * (float2(q & 15, (q >> 8) & 15) - 8));
                    } else if (q5Prefill) {
                        pair = half2(legacy_q5_pair(block + (q5Prefill == 6 ? 22 : 24) * band, params, part, pos.y));
                    } else if (gridPrefillOn) {
                        pair = half2(grid_pair(block, grid, band, part, pos.y));
                    } else if (q41Prefill) {
                        // The same nibble layout as IQ4_NL, linear in the code.
                        ushort q = *(device const ushort *)(block + 20 * band + 4 + 8 * (part % 2) + pos.y);
                        q >>= 4 * (part / 2);
                        pair = half2(params.x * float2(q & 15, (q >> 8) & 15) + params.y);
                    } else if (iq4Prefill) {
                        // Parts 0-1 hold the band's first 16 inputs in the low
                        // nibbles, parts 2-3 the last 16 in the high nibbles of
                        // the same bytes. The lane's two inputs are adjacent bytes.
                        device const uchar *codes = iq4nlPrefill ? block + 18 * band + 2 : block + 8 + 16 * band;
                        ushort q = *(device const ushort *)(codes + 8 * (part % 2) + pos.y);
                        q >>= 4 * (part / 2);
                        pair = half2(params.x * float2(iq4xsLevels[q & 15], iq4xsLevels[(q >> 8) & 15]));
                    } else {
                        ushort q = packed[part];
                        if (wideSum && (tokenTiles == 2 || tokenTiles == 3)) {
                            // Keep both nibbles in place and compensate for
                            // the second byte's position in the scale.
                            float2 values(q & (nibble ? 0x00f0 : 0x000f), q & (nibble ? 0xf000 : 0x0f00));
                            pair = half2(params.x * values * float2(1.f, 1.f / 256.f) - params.y);
                        } else {
                            q &= nibble ? 0xf0f0 : 0x0f0f;
                            pair = half2(params.x * float2(as_type<uchar2>(q)) - params.y);
                        }
                    }
                    if (tailFirst) {
                        trailing.accumulate(tailBase, b * bands + band,
                                            mlxTail ? 0 : pos.y, part, tail, pair, extra);
                    }
                    simdgroup_half8x8 w;
                    w.thread_elements()[0] = pair.x;
                    w.thread_elements()[1] = pair.y;
                    uint kTile = (b * bands + band) * 4 + part;
                    half4 activations;
                    if (paired) {
                        uint base = (kTile * tokenTiles + firstTile) / 2;
                        activations = ((device const half4 *)x)[base * 32 + lane];
                    }
                    #pragma clang loop unroll(full)
                    for (ushort t = 0; t < matrixTiles; t++) {
                        if (compact && part == 0)
                            inputs[t] = advance ? packedInput[(band * stride + firstTile + t) * 32] :
                                ((device const uint4 *)x)[(kTile / 4 * tokenTiles + t) * 32 + lane];
                        half2 activation = compact ? as_type<half2>(inputs[t][part]) :
                            paired ? (t == 0 ? activations.xy : activations.zw) :
                            x[(kTile * tokenTiles + firstTile + t) * 32 + lane];
                        simdgroup_half8x8 a;
                        a.thread_elements()[0] = activation.x;
                        a.thread_elements()[1] = activation.y;
                        if (wideSum) {
                            simdgroup_multiply_accumulate(sum[t], w, a, sum[t]);
                        } else {
                            // Cached and grouped projections match the half-dot rounding
                            // of their expanded MPS weights, including the final store.
                            auto dot = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
                            simdgroup_multiply_accumulate(dot, w, a, dot);
                            sum[t].thread_elements()[0] += float(dot.thread_elements()[0]);
                            sum[t].thread_elements()[1] += float(dot.thread_elements()[1]);
                        }
                    }
                    if (tail && !tailFirst) {
                        trailing.accumulate((device const uint4 *)x, b * bands + band,
                                            pos.y, part, tail, pair, extra);
                    }
                }
            }
        }
        if (advance && b + 1 < blocks) packedInput += bands * stride * 32;
    }

    if (tail) store_tail(out, s, extra, row, pos.y, tail);
    if (ragged && row >= s.outputs) return;
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < matrixTiles; t++) {
        uint token = 8 * (firstTile + t) + pos.y;
        float2 pair(sum[t].thread_elements()[0], sum[t].thread_elements()[1]);
        // Match the half result storage of the displaced MPS product.
        if (!wideSum || (legacyQ5 && s.inputs % 256 != 0)) pair = float2(half2(pair));
        if (token < s.tokens) out[ulong(token) * s.outputs + row] = pair.x;
        if (token + 1 < s.tokens) out[ulong(token + 1) * s.outputs + row] = pair.y;
    }
}

// Each SIMD group computes W times the transposed activation tile.
// Reuse each decoded weight across up to 32 tokens without rounding
// activations or weights to half. Clamp only the reads of missing rows.
template <ushort T, ushort C, ushort U = 1>
inline void quant_batch_f32_tile(device const float *x, device const uchar *w, device float *out,
                             device const uchar4 *grid, constant Shape &s, uint2 g, ushort lane, ushort sg) {
    const uint bands = q5Prefill ? 1 : 8;
    uint m = s.tokens, k = s.inputs, n = s.outputs, blocks = k / (bands * 32);
    ushort2 pos = fragment_position(lane);
    uint col = (2 * g.x + sg) * C * 8 + pos.x, first = g.y * 8 * T;
    const uint bytes = q5Prefill == 6 ? 22 : q5Prefill == 7 ? 24 :
                       gridPrefillOn ? gridBlockBytes : lowKPrefill == 10 ? 84 : lowKPrefill == 11 ? 110 :
                       iq4nlPrefill ? 144 : q41Prefill ? 160 : 136;
    uint stride = blocks * bytes;
    simdgroup_float8x8 sum[C][T];
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < C; c++)
        for (ushort t = 0; t < T; t++)
            sum[c][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    // IQ4_XS shares a half scale across eight signed
    // six-bit codes. IQ4_NL and Q4_1 store a scale per 32 weights.
    for (uint i = 0; i < blocks; i++) {
        uint high[C], low[C];
        float d[C];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < C; c++) {
            device const uchar *p = w + ulong(col + c * 8) * stride + i * bytes;
            if (q5Prefill || gridPrefillOn || lowKPrefill || iq4nlPrefill || q41Prefill) continue;
            d[c] = float(*(device const half *)p);
            high[c] = *(device const ushort *)(p + 2);
            low[c] = *(device const uint *)(p + 4);
        }
        #pragma clang loop unroll_count(U)
        for (ushort sub = 0; sub < bands; sub++) {
            float scale[C], bias[C];
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < C; c++) {
                if (q5Prefill || gridPrefillOn || lowKPrefill) continue;
                if (iq4nlPrefill || q41Prefill) {
                    device const uchar *p = w + ulong(col + c * 8) * stride + i * bytes + sub * (bytes / 8);
                    scale[c] = float(*(device const half *)p);
                    if (q41Prefill) bias[c] = float(*(device const half *)(p + 2));
                    continue;
                }
                uint code = ((low[c] >> (4 * sub)) & 15) | (((high[c] >> (2 * sub)) & 3) << 4);
                scale[c] = d[c] * float(int(code) - 32);
            }
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; j++) {
                simdgroup_float8x8 a[C];
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < C; c++) {
                    device const uchar *p = w + ulong(col + c * 8) * stride + i * bytes;
                    if (q5Prefill) {
                        const float scale = *(device const half *)p;
                        const float bias = q5Prefill == 7 ? float(*(device const half *)(p + 2)) : 0;
                        float2 v = legacy_q5_pair(p, float2(scale, bias), j, pos.y);
                        a[c].thread_elements()[0] = v.x;
                        a[c].thread_elements()[1] = v.y;
                        continue;
                    }
                    if (gridPrefillOn || lowKPrefill) {
                        float2 pair = gridPrefillOn ? grid_pair(p, grid, sub, j, pos.y)
                                                    : low_k_pair(p, sub, j, pos.y);
                        a[c].thread_elements()[0] = pair.x;
                        a[c].thread_elements()[1] = pair.y;
                        continue;
                    }
                    // Two adjacent bytes give this lane its pair. The first
                    // two products read low nibbles, the next two high.
                    uint codes = iq4nlPrefill ? 2 + sub * 18 : q41Prefill ? 4 + sub * 20 : 8 + sub * 16;
                    ushort q = *(device const ushort *)(p + codes + (j % 2) * 8 + pos.y);
                    q >>= 4 * (j / 2);
                    for (ushort h = 0; h < 2; h++) {
                        ushort code = (q >> (8 * h)) & 15;
                        a[c].thread_elements()[h] = q41Prefill ? scale[c] * float(code) + bias[c]
                                                              : scale[c] * iq4xsLevels[code];
                    }
                }
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < T; t++) {
                    simdgroup_float8x8 b;
                    uint token = first + t * 8 + pos.y;
                    uint off = (i * bands + sub) * 32 + j * 8 + pos.x;
                    b.thread_elements()[0] = x[ulong(min(token, m - 1)) * k + off];
                    b.thread_elements()[1] = x[ulong(min(token + 1, m - 1)) * k + off];
                    #pragma clang loop unroll(full)
                    for (ushort c = 0; c < C; c++)
                        simdgroup_multiply_accumulate(sum[c][t], a[c], b, sum[c][t]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < C; c++) {
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < T; t++) {
            uint token = first + t * 8 + pos.y;
            if (token < m) out[ulong(token) * n + col + c * 8] = sum[c][t].thread_elements()[0];
            if (token + 1 < m) out[ulong(token + 1) * n + col + c * 8] = sum[c][t].thread_elements()[1];
        }
    }
}

// The low two bits encode the token tile count minus one. Bit two
// selects two output fragments. Unroll two bands only for the middle
// single-fragment cases, where there is room for the extra registers.
kernel void quant_batch_f32(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                        device float *out [[buffer(2)]], constant Shape &s [[buffer(3)]],
                        device const uchar4 *entries [[buffer(4), function_constant(gridPrefillOn)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar4 *grid = nullptr;
    if (gridPrefillOn) grid = entries;
    if (tokenTiles == 0)
        quant_batch_f32_tile<1, 1>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 1)
        quant_batch_f32_tile<2, 1, 2>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 2)
        quant_batch_f32_tile<3, 1, 2>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 3)
        quant_batch_f32_tile<4, 1>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 4)
        quant_batch_f32_tile<1, 2>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 5)
        quant_batch_f32_tile<2, 2>(x, w, out, grid, s, group, lane, sg);
    else if (tokenTiles == 6)
        quant_batch_f32_tile<3, 2>(x, w, out, grid, s, group, lane, sg);
    else
        quant_batch_f32_tile<4, 2>(x, w, out, grid, s, group, lane, sg);
}

// One SIMD group computes 16 outputs across 64 tokens. Both output
// fragments consume the same packed activation. Keep project_tile's
// input order, half operands and FP32 accumulation.
kernel void mlx4_prefill_wide(device const uint4 *input [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort channels = 2, tiles = 8;
    ushort2 pos = fragment_position(lane);
    uint col = group.x * 16 + pos.x, first = group.y * tiles;
    uint stride = compact_tiles(s.tokens), pitch = s.inputs / 64 * 36;
    weights += ulong(col) * pitch;
    input += first * 32 + lane;

    simdgroup_float8x8 sum[channels][tiles];
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < channels; c++)
        for (ushort t = 0; t < tiles; t++)
            sum[c][t] = make_filled_simdgroup_matrix<float,8,8>(0.f);

    for (uint base = 0; base < s.inputs; base += 64) {
        float2 factors[channels];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < channels; c++)
            factors[c] = mlx4_prefill_params(weights + 8*c*pitch, s.inputs, base/64);

        // A 64-input quantization group spans two 32-input bands.
        #pragma clang loop unroll(full)
        for (ushort band = 0; band < 2; band++) {
            uint4 values[tiles];
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < tiles; t++)
                values[t] = input[((base/32 + band)*stride + t)*32];

            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; part++) {
                simdgroup_half8x8 w[channels];
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < channels; c++) {
                    uchar q = weights[8*c*pitch + base/2 + band*16 + part*4 + pos.y/2];
                    half2 pair = half2(factors[c].x * float2(q & 15, q >> 4) + factors[c].y);
                    w[c].thread_elements()[0] = pair.x;
                    w[c].thread_elements()[1] = pair.y;
                }
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < tiles; t++) {
                    half2 pair = as_type<half2>(values[t][part]);
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = pair.x;
                    a.thread_elements()[1] = pair.y;
                    #pragma clang loop unroll(full)
                    for (ushort c = 0; c < channels; c++)
                        simdgroup_multiply_accumulate(sum[c][t], w[c], a, sum[c][t]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tiles; t++) {
        uint token = 8*(first + t) + pos.y;
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < channels; c++) {
            if (token < s.tokens) out[ulong(token)*s.outputs + col + 8*c] = sum[c][t].thread_elements()[0];
            if (token + 1 < s.tokens) out[ulong(token+1)*s.outputs + col + 8*c] = sum[c][t].thread_elements()[1];
        }
    }
}

kernel void quant_prefill(device const half2 *x [[buffer(0)]],
                          device const uchar *weights [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant Shape &s [[buffer(3)]],
                          device const uchar4 *gridEntries [[buffer(4), function_constant(gridPrefillOn)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort simds [[simdgroups_per_threadgroup]],
                          ushort simd [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    uint outputGroup = group.x;
    uint tokenSlice = group.y;
    if (shortPrefillStripe) {
        uint stripe = group.x / shortPrefillStripe;
        uint slices = tokenTiles / prefillSliceTiles;
        outputGroup = (stripe / slices) * shortPrefillStripe + group.x % shortPrefillStripe;
        tokenSlice = stripe % slices;
    }
    uint row = 8 * (simds * outputGroup + simd);
    if (row >= s.outputs) return;
    // Put the shorter groups first. Each skips one unused eight-row
    // tile, so every later group shifts left by that many tiles.
    // Keep both loop bounds constant for the matrix accumulator array.
    uint first = tokenSlice * prefillSliceTiles;
    // Two K-quant slices may need only nine live tiles (four plus
    // five). Their packed stride still includes the tenth tile.
    if ((!otherPrefill && prefillSliceTiles >= 5 && s.tokens > 64) ||
        (legacyQ5 && prefillSliceTiles >= 6 && s.tokens > 128)) {
        uint slices = (s.tokens + 63) / 64;
        uint shortSlices = slices * prefillSliceTiles - (s.tokens + 7) / 8;
        first -= min(tokenSlice, shortSlices);
        if (tokenSlice < shortSlices) {
            if (q6)
                project_tile<true>(x, weights, out, s, row, row, first, lane, prefillSliceTiles - 1, raggedPrefill, floatPrefillSum);
            else
                project_tile<false>(x, weights, out, s, row, row, first, lane, prefillSliceTiles - 1, raggedPrefill, floatPrefillSum);
            return;
        }
    }
    if (q6) {
        project_tile<true>(x, weights, out, s, row, row, first, lane, prefillSliceTiles, raggedPrefill, floatPrefillSum, tailRows);
    } else {
        device const uchar4 *grid = nullptr;
        if (gridPrefillOn) grid = gridEntries;
        project_tile<false>(x, weights, out, s, row, row, first, lane, prefillSliceTiles, raggedPrefill, floatPrefillSum, tailRows, grid);
    }
}

kernel void mixed_prefill(device const half2 *x [[buffer(0)]],
                          device const uchar *weights [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant Shape &s [[buffer(3)]],
                          device const uchar *wk [[buffer(4)]],
                          device const uchar *wv [[buffer(5)]],
                          constant uint *segments [[buffer(6)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort simd [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    uint row = 8 * (2 * group.x + simd);
    if (row >= s.outputs) return;
    uint segment = 0, start = 0;
    if (row >= segments[1]) {
        segment = 2;
        start = segments[1];
        weights = wv;
    } else if (row >= segments[0]) {
        segment = 1;
        start = segments[0];
        weights = wk;
    }
    if (segments[2] & (1u << segment)) {
        project_tile<true>(x, weights, out, s, row, row - start, 0, lane, tokenTiles);
    } else {
        project_tile<false>(x, weights, out, s, row, row - start, 0, lane, tokenTiles);
    }
}

struct AttentionShape {
    uint queries;
    uint keys;
    uint heads;
    uint kvHeads;
    uint firstQuery;
    uint tileRows;
    float scale;
};

// Four SIMD groups score 8 queries against 32 keys of one attention head.
// Only the part of the score matrix visible through the causal mask is read
// by cached_values. The scratch rows start at zero for each query tile.
kernel void cached_scores(device const float *q [[buffer(0)]],
                          device const uchar *keys [[buffer(1)]],
                          device float *scores [[buffer(2)]],
                          constant AttentionShape &s [[buffer(3)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          ushort simd [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    uint h = group.z;
    uint firstRow = 8 * group.y;
    uint firstKey = 8 * (4 * group.x + simd);
    uint prefix = s.keys - s.queries;
    if (firstKey >= prefix + s.firstQuery + min(s.tileRows, firstRow + 8)) return;

    ushort2 pos = fragment_position(lane);
    uint row = firstRow + pos.x;
    uint key = firstKey + pos.y;
    uint kvHead = h / (s.heads / s.kvHeads);
    ulong qBase = (ulong(s.firstQuery + min(row, s.tileRows - 1)) * s.heads + h) * 64;
    ulong k0 = (ulong(min(key, s.keys - 1)) * s.kvHeads + kvHead) * 64;
    ulong k1 = (ulong(min(key + 1, s.keys - 1)) * s.kvHeads + kvHead) * 64;
    auto sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (ushort d = 0; d < 64; d += 8) {
        simdgroup_float8x8 a, b;
        a.thread_elements()[0] = q[qBase + d + pos.y];
        a.thread_elements()[1] = q[qBase + d + pos.y + 1];
        if (halfKV) {
            b.thread_elements()[0] = ((device const half *)keys)[k0 + d + pos.x];
            b.thread_elements()[1] = ((device const half *)keys)[k1 + d + pos.x];
        } else {
            b.thread_elements()[0] = ((device const float *)keys)[k0 + d + pos.x];
            b.thread_elements()[1] = ((device const float *)keys)[k1 + d + pos.x];
        }
        simdgroup_multiply_accumulate(sum, a, b, sum);
    }
    if (row >= s.tileRows || key >= s.keys) return;
    ulong offset = (ulong(row) * s.heads + h) * s.keys + key;
    scores[offset] = sum.thread_elements()[0] * s.scale;
    if (key + 1 < s.keys) scores[offset + 1] = sum.thread_elements()[1] * s.scale;
}

// Shared latent keys let one matrix fragment score eight query heads at once.
kernel void shared_cache_scores(device const float *queries [[buffer(0)]],
                                device const uchar *cache [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant int *p [[buffer(3)]],
                                constant float &scale [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                ushort simd [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    uint sq = p[0], sk = p[1], heads = p[2], width = p[4];
    uint rows = sq * heads;
    uint firstRow = 8 * group.y;
    uint firstKey = 8 * (4 * group.x + simd);
    uint prefix = sk - sq;
    if (firstKey >= prefix + (min(rows, firstRow + 8) - 1) / heads + 1) return;

    ushort2 pos = fragment_position(lane);
    uint row = firstRow + pos.x;
    uint key = firstKey + pos.y;
    ulong qBase = ulong(min(row, rows - 1)) * width;
    ulong k0 = ulong(min(key, sk - 1)) * width;
    ulong k1 = ulong(min(key + 1, sk - 1)) * width;
    auto sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint d = 0; d < width; d += 8) {
        simdgroup_float8x8 a, b;
        a.thread_elements()[0] = queries[qBase + d + pos.y];
        a.thread_elements()[1] = queries[qBase + d + pos.y + 1];
        ulong offset0 = k0 + d + pos.x, offset1 = k1 + d + pos.x;
        if (halfKV) {
            b.thread_elements()[0] = float(((device const half *)cache)[offset0]);
            b.thread_elements()[1] = float(((device const half *)cache)[offset1]);
        } else {
            b.thread_elements()[0] = ((device const float *)cache)[offset0];
            b.thread_elements()[1] = ((device const float *)cache)[offset1];
        }
        simdgroup_multiply_accumulate(sum, a, b, sum);
    }
    uint end = prefix + row / heads + 1;
    if (row >= rows || key >= end) return;
    ulong offset = ulong(row) * sk + key;
    scores[offset] = sum.thread_elements()[0] * scale;
    if (key + 1 < end) scores[offset + 1] = sum.thread_elements()[1] * scale;
}

constant bool pagedMLA [[function_constant(26)]];
struct LatentSlab { device const half *rows; };

// Each page holds 32 compressed rows, with the 64 rotary channels last.
inline device const half *latent_page(device const LatentSlab *slabs, device const uint *table,
                                       uint slot, uint stride, uint key) {
    uint page = table[slot * stride + key / 32];
    return slabs[page >> 16].rows + (page & 0xffffu) * 32 * 576;
}

// One SIMD group scores 16 keys against all 16 heads of a DeepSeek
// query. Reuse each key fragment across both head tiles and each query
// fragment across both key tiles. Preserve the 8-channel reduction order.
template<ushort rows, ushort cols, bool Paged>
inline void mla_score_tile(device const float2 *queries, device const half *cache,
    device float *scores, constant uint *p, float scale, device const LatentSlab *slabs,
    device const uint *table, constant uint2 *states, uint2 group, ushort simd, ushort lane) {
    uint firstRow = group.y * (8 * rows);
    uint firstKey = (4 * group.x + simd) * (8 * cols);
    uint keys = p[1], end = keys - p[0] + min(p[0], (group.y + 1) * (rows / 2u));
    if (Paged) end = states[group.y].y + 1;
    if (firstKey >= end) return;
    // Paged decode uses 16-key fragments that never cross a page boundary.
    uint limit = keys;
    if (Paged) {
        cache = latent_page(slabs, table, states[group.y].x, p[3], firstKey);
        limit = min(32u, end - (firstKey & ~31u));
    }
    ushort2 pos = fragment_position(lane);
    uint row = firstRow + pos.x, key = (Paged ? firstKey % 32 : firstKey) + pos.y;
    simdgroup_float8x8 sum[rows][cols];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; r++)
        for (ushort c = 0; c < cols; c++)
            sum[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    #pragma clang loop unroll_count(2)
    for (uint d = 0; d < 576; d += 8) {
        simdgroup_float8x8 a[rows];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < rows; r++) {
            uint qrow = row + 8 * r;
            if (rows > 2) qrow = min(qrow, p[0] * 16 - 1);
            float2 q = queries[qrow * 288 + (d + pos.y) / 2];
            a[r].thread_elements()[0] = q.x;
            a[r].thread_elements()[1] = q.y;
        }
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < cols; c++) {
            simdgroup_float8x8 b;
            b.thread_elements()[0] = float(cache[min(key + 8 * c, limit - 1) * 576 + d + pos.x]);
            b.thread_elements()[1] = float(cache[min(key + 8 * c + 1, limit - 1) * 576 + d + pos.x]);
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < rows; r++)
                simdgroup_multiply_accumulate(sum[r][c], a[r], b, sum[r][c]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; r++) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < cols; c++) {
            if (rows > 2 && row + 8 * r >= p[0] * 16) continue;
            uint k = firstKey + pos.y + 8 * c;
            uint offset = (row + 8 * r) * keys + k;
            if (k < end) scores[offset] = sum[r][c].thread_elements()[0] * scale;
            if (k + 1 < end) scores[offset+1] = sum[r][c].thread_elements()[1] * scale;
        }
    }
}

kernel void mla_scores(device const float2 *queries [[buffer(0)]],
    device const half *cache [[buffer(1)]], device float *scores [[buffer(2)]],
    constant uint *p [[buffer(3)]], constant float &scale [[buffer(4)]],
    device const LatentSlab *slabs [[buffer(5), function_constant(pagedMLA)]],
    device const uint *table [[buffer(6), function_constant(pagedMLA)]],
    constant uint2 *states [[buffer(7), function_constant(pagedMLA)]],
    uint2 group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (pagedMLA) mla_score_tile<2, 2, true>(queries, cache, scores, p, scale, slabs, table, states, group, simd, lane);
    else mla_score_tile<2, 2, false>(queries, cache, scores, p, scale, nullptr, nullptr, nullptr, group, simd, lane);
}

// Two complete DeepSeek query tokens share each tile of 32 keys.
kernel void mla_wide_scores(device const float2 *queries [[buffer(0)]],
    device const half *cache [[buffer(1)]], device float *scores [[buffer(2)]],
    constant uint *p [[buffer(3)]], constant float &scale [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    mla_score_tile<4, 4, false>(queries, cache, scores, p, scale, nullptr, nullptr, nullptr, group, simd, lane);
}

// The rectangular reference assigns successive 32-key blocks to its SIMD
// groups in rotation. Keep each group's peak, mass and weighted values
// across key blocks so a long prompt can use bounded recorder scratch.
struct MLAKeyBlock {
    uint keys, prefix, firstKey, last;
};

inline uint mla_block_end(constant MLAKeyBlock &block, uint row) {
    uint visible = block.prefix + row / 16 + 1;
    return visible > block.firstKey ? min(block.keys, visible - block.firstKey) : 0;
}

inline float4 mla_ordered_cache4(device const uchar *cache, ulong index) {
    return halfKV ? float4(((device const half4 *)cache)[index]) : ((device const float4 *)cache)[index];
}

// Eight heads share each key load. Match mha_rect_f32's float4 dot and
// ascending feature accumulation before applying the attention scale.
kernel void mla_ordered_scores(device const float4 *query [[buffer(0)]],
    device const uchar *cache [[buffer(1)]], device float *scores [[buffer(2)]],
    constant MLAKeyBlock &block [[buffer(3)]], constant float &scale [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y * 8, key = gid.x;
    if (key >= mla_block_end(block, row)) return;
    query += row * 144;
    ulong entry = (ulong(block.firstKey) + key) * 144;
    float sums[8] = {};
    #pragma clang loop unroll_count(4)
    for (uint d = 0; d < 144; d++) {
        float4 value = mla_ordered_cache4(cache, entry + d);
        for (ushort h = 0; h < 8; h++) sums[h] += dot(query[h * 144 + d], value);
    }
    for (ushort h = 0; h < 8; h++) scores[(row + h) * block.keys + key] = sums[h] * scale;
}

kernel void mla_ordered_softmax(device float *scores [[buffer(0)]],
    device float *retains [[buffer(1)]], device float2 *stats [[buffer(2)]],
    constant MLAKeyBlock &block [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    ushort simds [[simdgroups_per_threadgroup]], ushort part [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint end = mla_block_end(block, row);
    scores += row * block.keys;
    retains += row * ((block.keys + 31) / 32);
    float2 previous = block.firstKey ? stats[row * simds + part] : float2(-INFINITY, 0.f);
    float peak = previous.x, mass = previous.y;
    for (uint first = part * 32; first < end; first += 32 * simds) {
        uint key = first + lane;
        float score = key < end ? scores[key] : -INFINITY;
        float nextPeak = max(peak, simd_max(score));
        float retain = exp(peak - nextPeak), prob = exp(score - nextPeak);
        mass = retain * mass + simd_sum(prob);
        if (key < end) scores[key] = prob;
        if (lane == 0) retains[first / 32] = retain;
        peak = nextPeak;
    }
    if (lane == 0) stats[row * simds + part] = float2(peak, mass);
}

kernel void mla_ordered_values(device const float *weights [[buffer(0)]],
    device const uchar *cache [[buffer(1)]], device const float *retains [[buffer(2)]],
    device const float2 *stats [[buffer(3)]], device float4 *output [[buffer(4)]],
    constant MLAKeyBlock &block [[buffer(5)]], device float4 *carry [[buffer(6)]],
    threadgroup float4 *partials [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]], ushort simds [[simdgroups_per_threadgroup]],
    ushort part [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // All four heads belong to the same token and have the same causal end.
    uint row = group.y * 4, col = group.x * 32 + lane;
    uint end = mla_block_end(block, row), groups = (block.keys + 31) / 32;
    ulong entry = ulong(block.firstKey) * 144;
    float4 sums[4];
    for (ushort r = 0; r < 4; r++) {
        sums[r] = block.firstKey ? carry[((row + r) * simds + part) * 128 + col] : float4(0.f);
    }
    for (uint first = part * 32; first < end; first += 32 * simds) {
        float prob[4];
        for (ushort r = 0; r < 4; r++) {
            sums[r] *= retains[(row + r) * groups + first / 32];
            prob[r] = first + lane < end ? weights[(row + r) * block.keys + first + lane] : 0.f;
        }
        for (uint j = 0; j < min(32u, end - first); j++) {
            float4 value = mla_ordered_cache4(cache, entry + (first + j) * 144 + col);
            for (ushort r = 0; r < 4; r++) sums[r] = fma(simd_broadcast(prob[r], j), value, sums[r]);
        }
    }
    if (!block.last) {
        for (ushort r = 0; r < 4; r++) carry[((row + r) * simds + part) * 128 + col] = sums[r];
        return;
    }
    // On a single key block the reference launches one SIMD group per
    // 32 keys, up to the dispatched group count. A single group
    // divides directly by mass.
    uint parts = block.firstKey ? uint(simds) : min(uint(simds), groups);
    if (parts == 1) {
        if (part == 0) {
            for (ushort r = 0; r < 4; r++)
                output[(row + r) * 128 + col] = sums[r] / stats[(row + r) * simds].y;
        }
        return;
    }
    for (ushort r = 0; r < 4; r++) partials[(part * 4 + r) * 32 + lane] = sums[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    for (ushort r = 0; r < 4; r++) {
        float peak = -INFINITY, mass = 0.f;
        float4 value = 0.f;
        for (ushort j = 0; j < parts; j++) peak = max(peak, stats[(row + r) * simds + j].x);
        for (ushort j = 0; j < parts; j++) {
            float2 state = stats[(row + r) * simds + j];
            float weight = exp(state.x - peak);
            mass += weight * state.y;
            value = fma(weight, partials[(j * 4 + r) * 32 + lane], value);
        }
        output[(row + r) * 128 + col] = value / mass;
    }
}

// Each SIMD group computes 16 query/head rows by 32 value features. Walk
// the keys in order so reducing a long prefix needs no partial output buffers.
kernel void mla_wide_values(device const float *probabilities [[buffer(0)]],
    device const half *cache [[buffer(1)]], device float *output [[buffer(2)]],
    constant uint &keys [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    uint row = group.y * 16 + pos.x;
    uint col = (group.x * 4 + simd) * 32 + pos.y;
    simdgroup_float8x8 sums[2][4];
    for (ushort r = 0; r < 2; r++)
        for (ushort c = 0; c < 4; c++)
            sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint base = 0; base < keys; base += 8) {
        simdgroup_float8x8 weights[2];
        for (ushort r = 0; r < 2; r++) {
            device const float *p = probabilities + (row + 8 * r) * keys;
            weights[r].thread_elements()[0] = base + pos.y < keys ? p[base + pos.y] : 0.f;
            weights[r].thread_elements()[1] = base + pos.y + 1 < keys ? p[base + pos.y + 1] : 0.f;
        }
        for (ushort c = 0; c < 4; c++) {
            uint at = min(base + pos.x, keys - 1) * 576 + col + 8 * c;
            float2 pair = float2(*(device const half2 *)(cache + at));
            simdgroup_float8x8 values;
            values.thread_elements()[0] = pair.x;
            values.thread_elements()[1] = pair.y;
            for (ushort r = 0; r < 2; r++)
                simdgroup_multiply_accumulate(sums[r][c], weights[r], values, sums[r][c]);
        }
    }
    for (ushort r = 0; r < 2; r++) {
        for (ushort c = 0; c < 4; c++) {
            uint at = (row + 8 * r) * 512 + col + 8 * c;
            *(device float2 *)(output + at) = float2(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
        }
    }
}

// Normalize visible keys and zero the masked suffix for the dense value
// projection. Recomputing exp avoids writing intermediate probabilities.
// Unroll independent loads while retaining each lane's summation order.
kernel void shared_cache_softmax(device float *scores [[buffer(0)]],
    constant uint *p [[buffer(1)]], constant float &scale [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    // Round the scaled score before subtracting the peak, as when MPS
    // stored the scaled product in the float32 score buffer.
    #pragma clang fp contract(off)
    uint sq = p[0], sk = p[1], heads = p[2];
    uint row = group * 4 + simd;
    if (row >= sq * heads) return;
    uint end = sk - sq + row / heads + 1;
    device float *data = scores + ulong(row) * sk;
    float peak = -INFINITY;
    #pragma clang loop unroll_count(8)
    for (uint j = lane; j < end; j += 32) peak = max(peak, data[j] * scale);
    peak = simd_max(peak);
    float mass = 0.f;
    #pragma clang loop unroll_count(8)
    for (uint j = lane; j < end; j += 32) mass += exp(data[j] * scale - peak);
    float inv = 1.f / simd_sum(mass);
    uint j = lane;
    #pragma clang loop unroll_count(8)
    for (; j < end; j += 32) data[j] = exp(data[j] * scale - peak) * inv;
    for (; j < sk; j += 32) data[j] = 0.f;
}

// Update the online softmax over one key block. The subsequent MPS
// product adds this block's contribution to the rescaled previous result.
kernel void shared_cache_block_softmax(device float *scores [[buffer(0)]],
    constant uint *p [[buffer(1)]], constant float &scale [[buffer(2)]],
    device float2 *stats [[buffer(3)]], device float *output [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    uint rows = p[0], keys = p[1], heads = p[2], prefix = p[3], firstKey = p[4], rank = p[5];
    uint row = group * 4 + simd;
    if (row >= rows * heads) return;
    uint visible = prefix + row / heads + 1;
    uint end = min(keys, visible - min(visible, firstKey));
    device float *data = scores + ulong(row) * keys;
    if (end == 0) {
        for (uint j = lane; j < keys; j += 32) data[j] = 0.f;
        return;
    }
    float peak = -INFINITY;
    for (uint j = lane; j < end; j += 32) peak = max(peak, data[j] * scale);
    peak = simd_max(peak);
    float2 previous = float2(peak, 0.f);
    if (firstKey) {
        if (lane == 0) previous = stats[row];
        previous.x = simd_broadcast_first(previous.x);
        previous.y = simd_broadcast_first(previous.y);
    }
    peak = max(previous.x, peak);
    float mass = 0.f;
    for (uint j = lane; j < end; j += 32) mass += exp(data[j] * scale - peak);
    float retained = previous.y * exp(previous.x - peak);
    mass = simd_sum(mass) + retained;
    if (!lane) stats[row] = float2(peak, mass);
    float inv = 1.f / mass;
    uint j = lane;
    for (; j < end; j += 32) data[j] = exp(data[j] * scale - peak) * inv;
    for (; j < keys; j += 32) data[j] = 0.f;
    if (firstKey) {
        device float *prior = output + ulong(row) * rank;
        for (uint col = lane; col < rank; col += 32) prior[col] *= retained * inv;
    }
}

// Decode reads each shared latent value row once for every query head. A group
// owns one key chunk and up to sixteen score rows. Every thread keeps two value
// features for all rows, so one value load feeds sixteen heads. The group writes
// unnormalized partial sums with their chunk peak and mass; a merge pass
// combines the chunks.
constant ushort sharedSplitRows = 16;
constant ushort sharedSplitChunk = 256;

kernel void shared_cache_split_values(device const float *scores [[buffer(0)]],
                                      device const uchar *cache [[buffer(1)]],
                                      device float *partials [[buffer(2)]],
                                      device float2 *stats [[buffer(3)]],
                                      constant uint *p [[buffer(4)]],
                                      device const LatentSlab *slabs [[buffer(5), function_constant(pagedMLA)]],
                                      device const uint *table [[buffer(6), function_constant(pagedMLA)]],
                                      constant uint2 *states [[buffer(7), function_constant(pagedMLA)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort simd [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    uint sq = p[0], sk = p[1], heads = p[2], width = p[3], rank = p[4], chunk = p[5];
    uint rows = sq * heads, chunks = (sk + chunk - 1) / chunk;
    uint first = group.x * chunk, firstRow = group.y * sharedSplitRows;
    uint visibleKeys = pagedMLA ? states[group.y].y + 1 : sk;
    uint count = min(chunk, max(visibleKeys, first) - first);
    ushort localRows = ushort(min(uint(sharedSplitRows), rows - firstRow));
    threadgroup float weights[sharedSplitRows][sharedSplitChunk];

    // Eight simdgroups normalize two rows each against the chunk peak.
    for (ushort r = simd; r < sharedSplitRows; r += 8) {
        uint row = firstRow + r;
        uint end = pagedMLA ? first + count :
            (r < localRows ? min(sk - sq + row / heads + 1, first + count) : first);
        uint visible = end > first ? end - first : 0;
        device const float *data = scores + ulong(row) * sk + first;
        float peak = -INFINITY;
        for (uint j = lane; j < visible; j += 32) peak = max(peak, data[j]);
        peak = simd_max(peak);
        float mass = 0.f;
        for (uint j = lane; j < count; j += 32) {
            float e = j < visible ? exp(data[j] - peak) : 0.f;
            weights[r][j] = e;
            mass += e;
        }
        mass = simd_sum(mass);
        if (lane == 0 && r < localRows) stats[ulong(row) * chunks + group.x] = float2(peak, mass);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = 2 * uint(tid); col < rank; col += 512) {
        float2 acc[sharedSplitRows];
        for (ushort r = 0; r < sharedSplitRows; ++r) acc[r] = 0;
        // Resolve a new address only at physical page boundaries. A
        // contiguous cache can traverse the whole chunk in one loop.
        const uint span = pagedMLA ? 32 : sharedSplitChunk;
        for (uint page = 0; page < count; page += span) {
            device const half *base = (device const half *)cache;
            ulong start = ulong(first + page) * width + col;
            if (pagedMLA) {
                base = latent_page(slabs, table, states[group.y].x, p[7], first + page);
                start = col;
            }
            #pragma clang loop unroll_count(4)
            for (uint j = 0; j < min(span, count - page); ++j) {
                ulong offset = start + j * width;
                float2 value = halfKV ? float2(*(device const half2 *)(base + offset))
                                      : *(device const float2 *)((device const float *)cache + offset);
                for (ushort r = 0; r < sharedSplitRows; ++r) acc[r] = fma(weights[r][page+j], value, acc[r]);
            }
        }
        for (ushort r = 0; r < localRows; ++r)
            *(device float2 *)(partials + (ulong(firstRow + r) * chunks + group.x) * rank + col) = acc[r];
    }
}

// Combine the chunk partials of shared_cache_split_values into normalized rows.
kernel void shared_cache_merge_values(device const float *partials [[buffer(0)]],
                                      device const float2 *stats [[buffer(1)]],
                                      device float *out [[buffer(2)]],
                                      constant uint *p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    // 64 columns by four chunk slices: each slice walks a quarter of the
    // chunks, so four times as many threads keep loads in flight.
    uint rank = p[4], chunks = p[6];
    ushort lane = tid % 64, slice = tid / 64;
    uint row = group.y, col = group.x * 64 + lane;
    device const float2 *rowStats = stats + ulong(row) * chunks;
    float peak = -INFINITY;
    for (uint c = 0; c < chunks; ++c) peak = max(peak, rowStats[c].x);
    float mass = 0.f, sum = 0.f;
    if (col < rank) {
        for (uint c = slice; c < chunks; c += 4) {
            float2 st = rowStats[c];
            if (st.x == -INFINITY) continue;
            float w = exp(st.x - peak);
            mass += w * st.y;
            sum += w * partials[(ulong(row) * chunks + c) * rank + col];
        }
    }
    threadgroup float2 parts[4][64];
    parts[slice][lane] = float2(sum, mass);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice != 0 || col >= rank) return;
    float2 total = parts[0][lane] + parts[1][lane] + parts[2][lane] + parts[3][lane];
    out[ulong(row) * rank + col] = total.x / total.y;
}

// Split each value vector into alternating strips of four adjacent features.
inline ushort cached_value_feature(ushort element, ushort strip) {
    return (element / 4) * 8 + strip * 4 + element % 4;
}

inline float2 cached_merge_factors(float peak, float otherPeak, float next) {
    if (next == -INFINITY) return float2(0);
    return float2(exp(peak - next), exp(otherPeak - next));
}

// A group handles two queries for one head. Four adjacent threads share the
// same key lane. Two queries read the same values, and two strips cover all 64
// features. Each query retains the decode kernel's ascending key subsequence.
kernel void cached_values(device const float *scores [[buffer(0)]],
                          device const uchar *values [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant AttentionShape &s [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    ushort keyLane = tid / 4, row = (tid / 2) % 2, strip = tid % 2;
    uint h = group.x, localQuery = group.y * 2 + row;
    uint query = s.firstQuery + localQuery;
    uint end = localQuery < s.tileRows ? s.keys - s.queries + query + 1 : 0;
    uint kvHead = h / (s.heads / s.kvHeads);
    device const float *rowScores = scores + (ulong(min(localQuery, s.tileRows - 1)) * s.heads + h) * s.keys;

    float peak = -INFINITY, total = 0;
    float weighted[32] = {};
    for (uint j = keyLane; j < end; j += 32) {
        float score = rowScores[j], next = max(peak, score);
        float previous = exp(peak - next), weight = exp(score - next);
        total = previous * total + weight;
        ulong base = (ulong(j) * s.kvHeads + kvHead) * 64;
        for (ushort d = 0; d < 32; d++) {
            ulong index = base + cached_value_feature(d, strip);
            float v = halfKV ? float(((device const half *)values)[index])
                             : ((device const float *)values)[index];
            weighted[d] = fma(weight, v, previous * weighted[d]);
        }
        peak = next;
    }

    // The first two levels of the 32-key reduction cross SIMD groups.
    // Inactive query rows in the final tile also participate in the barriers.
    threadgroup float2 sums[16][2];
    threadgroup float partials[16][2][32][2];
    for (ushort stride = 16; stride >= 8; stride /= 2) {
        if (keyLane >= stride && keyLane < 2 * stride) {
            ushort slot = keyLane - stride;
            if (strip == 0) sums[slot][row] = float2(peak, total);
            for (ushort d = 0; d < 32; d++) partials[slot][row][d][strip] = weighted[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (keyLane < stride) {
            float2 other = sums[keyLane][row];
            float next = max(peak, other.x);
            float2 factors = cached_merge_factors(peak, other.x, next);
            for (ushort d = 0; d < 32; d++) {
                weighted[d] = fma(factors.y, partials[keyLane][row][d][strip], factors.x * weighted[d]);
            }
            total = factors.x * total + factors.y * other.y;
            peak = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (keyLane >= 8) return;

    // Eight logical key lanes remain in one SIMD group, four threads apart.
    for (ushort delta = 16; delta >= 4; delta /= 2) {
        float otherPeak = simd_shuffle_down(peak, delta);
        float otherTotal = simd_shuffle_down(total, delta);
        float next = max(peak, otherPeak);
        float2 factors = cached_merge_factors(peak, otherPeak, next);
        for (ushort d = 0; d < 32; d++) {
            float other = simd_shuffle_down(weighted[d], delta);
            weighted[d] = fma(factors.y, other, factors.x * weighted[d]);
        }
        total = factors.x * total + factors.y * otherTotal;
        peak = next;
    }
    if (keyLane == 0 && localQuery < s.tileRows) {
        ulong base = (ulong(query) * s.heads + h) * 64;
        for (ushort d = 0; d < 32; d++) out[base + cached_value_feature(d, strip)] = weighted[d] / total;
    }
}

// A packed projection stores gate followed by up in each row. Accumulate
// SwiGLU in float, including when both adjacent matrix products use half.
template <typename T>
inline T packed_swiglu(device const T *gu, uint width, uint2 id) {
    uint i = id.y * (2 * width) + id.x;
    float gate = float(gu[i]);
    return T((gate / (1.0f + exp(-gate))) * float(gu[i + width]));
}

kernel void swiglu_packed_f32(device const float *gu [[buffer(0)]], device float *out [[buffer(1)]],
                              constant uint &width [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    out[id.y * width + id.x] = packed_swiglu(gu, width, id);
}

kernel void swiglu_packed_f16(device const half *gu [[buffer(0)]], device half *out [[buffer(1)]],
                              constant uint &width [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    out[id.y * width + id.x] = packed_swiglu(gu, width, id);
}

// The first width-tail columns come from the GPU projection and the last
// tail columns from the CPU, both with gate and up side by side.
kernel void swiglu_split_f16(device const half *gu [[buffer(0)]], device const float *gate [[buffer(1)]],
                             device const float *up [[buffer(2)]], device half *out [[buffer(3)]],
                             constant uint2 &shape [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    uint head = shape.x - shape.y;
    if (id.x < head) {
        out[id.y * shape.x + id.x] = packed_swiglu(gu, head, id);
        return;
    }
    uint i = id.y * shape.y + id.x - head;
    float g = gate[i];
    out[id.y * shape.x + id.x] = half((g / (1.0f + exp(-g))) * up[i]);
}

kernel void add_half_residual(device const half *product [[buffer(0)]], device float *residual [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    residual[i] += float(product[i]);
}

struct ShortDecodeShape {
    uint keys, heads, kvHeads, queries;
    float scale;
};

// One group handles a query row and head. Compute each key's score once, then let
// eight SIMD groups update disjoint features. Each lane still visits the
// same keys and combines the same partials as the one-row decode kernel.
constant bool wideShortDecode [[function_constant(10)]];

template<ushort Width>
inline float short_decode_score(device const float *q, device const uchar *keys,
                                ulong base, float scale) {
    float dot = 0;
    for (ushort d = 0; d < Width; d++) {
        float k = halfKV ? float(((device const half *)keys)[base + d])
                         : ((device const float *)keys)[base + d];
        dot += q[d] * k;
    }
    return dot * scale;
}

template<ushort Width, bool LongCache, bool StreamKeys>
inline void short_decode_row(device const float *q, device const uchar *keys, device const uchar *values,
                             device float *out, constant ShortDecodeShape &s, threadgroup float *scores,
                             uint2 rowHead, ushort tid, ushort lane, ushort group) {
    uint head = rowHead.x, query = rowHead.y;
    uint end = s.keys - s.queries + query + 1;
    ulong queryBase = (ulong(query) * s.heads + head) * Width;
    constexpr ushort features = Width / 8;
    uint kvWidth = s.kvHeads * Width, kvOff = (head / (s.heads / s.kvHeads)) * Width;
    float peak = -INFINITY, total = 0, acc[features] = {};
    constexpr uint tileKeys = 4096;
    uint start = 0;
    for (;;) {
        uint count = StreamKeys ? min(tileKeys, end - start) : end;
        if (LongCache) {
            for (uint key = tid; key < count; key += 256) {
                ulong base = ulong(start + key) * kvWidth + kvOff;
                scores[key] = short_decode_score<Width>(q + queryBase, keys, base, s.scale);
            }
        } else if (tid < count) {
            scores[tid] = short_decode_score<Width>(q + queryBase, keys, ulong(tid) * kvWidth + kvOff, s.scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lane; j < count; j += 32) {
            float score = scores[j], next = max(peak, score);
            float previous = exp(peak - next), weight = exp(score - next);
            total = previous * total + weight;
            ulong base = ulong(start + j) * kvWidth + kvOff + group * features;
            for (ushort d = 0; d < features; d++) {
                float v = halfKV ? float(((device const half *)values)[base + d])
                                 : ((device const float *)values)[base + d];
                acc[d] = fma(weight, v, previous * acc[d]);
            }
            peak = next;
        }
        if (!StreamKeys || count == end - start) break;
        // A tile is a multiple of 32 keys, so each lane keeps the same
        // ascending key subsequence and softmax state across tiles.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        start += count;
    }
    for (ushort delta = 16; delta > 0; delta >>= 1) {
        float otherPeak = simd_shuffle_down(peak, delta), otherTotal = simd_shuffle_down(total, delta);
        float next = max(peak, otherPeak);
        float2 factors = cached_merge_factors(peak, otherPeak, next);
        for (ushort d = 0; d < features; d++) {
            float other = simd_shuffle_down(acc[d], delta);
            acc[d] = fma(factors.y, other, factors.x * acc[d]);
        }
        total = factors.x * total + factors.y * otherTotal;
        peak = next;
    }
    if (lane == 0) {
        for (ushort d = 0; d < features; d++) out[queryBase + group * features + d] = acc[d] / total;
    }
}

kernel void short_decode(device const float *q [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                         device const uchar *values [[buffer(2)]], device float *out [[buffer(3)]],
                         constant ShortDecodeShape &s [[buffer(4)]], uint2 rowHead [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                         ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[128];
    if (wideShortDecode) {
        short_decode_row<128, false, false>(q, keys, values, out, s, scores, rowHead, tid, lane, group);
    } else {
        short_decode_row<64, false, false>(q, keys, values, out, s, scores, rowHead, tid, lane, group);
    }
}

constant bool streamDecodeKeys [[function_constant(12)]];

kernel void decode_tiled(device const float *q [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                            device const uchar *values [[buffer(2)]], device float *out [[buffer(3)]],
                            constant ShortDecodeShape &s [[buffer(4)]], threadgroup float *scores [[threadgroup(0)]],
                            uint2 rowHead [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    if (!wideShortDecode) {
        short_decode_row<64, true, false>(q, keys, values, out, s, scores, rowHead, tid, lane, group);
    } else if (streamDecodeKeys) {
        short_decode_row<128, true, true>(q, keys, values, out, s, scores, rowHead, tid, lane, group);
    } else {
        short_decode_row<128, true, false>(q, keys, values, out, s, scores, rowHead, tid, lane, group);
    }
}

constant bool pairedQKAdd [[function_constant(19)]];

// A lane unpacks its weight pairs once and accumulates both requests.
kernel void qk_projection_two_rows(device const float2 *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort lanesPerOutput = 8;
    constexpr ushort teams = 32 / lanesPerOutput;
    const uint col = (2 * group + simd) * teams + lane / lanesPerOutput;
    if (col >= s.outputs) return;
    const ushort band = lane % lanesPerOutput;
    const uint blocks = s.inputs / 256;
    const bool q6 = projectionQuant == 14;
    const uint bytes = q6 ? 210 : 144;
    device const uchar *block = weight + ulong(col) * blocks * bytes;
    float2 sum = 0;
    for (uint b = 0; b < blocks; ++b, block += bytes) {
        const float d = *(device const half *)(block + (q6 ? 208 : 0));
        const float dmin = q6 ? 0.f : float(*(device const half *)(block + 2));
        const float2 factors = q6 ? float2(0) : q4_scale_min(block + 4, band, d, dmin);
        device const float2 *x = input + (b * 256 + band * 32) / 2;
        device const float2 *y = x + s.inputs / 2;
        #pragma clang loop unroll(full)
        for (ushort offset = 0; offset < 32; offset += 2) {
            const float2 w = q6 ? q6_pair(block, d, band, offset / 8, offset) :
                                  q4_pair(block, factors, band, offset);
            sum += float2(dot(x[offset / 2], w), dot(y[offset / 2], w));
        }
    }
    for (ushort offset = 1; offset < lanesPerOutput; offset *= 2)
        sum += simd_shuffle_xor(sum, offset);
    if (lane % lanesPerOutput == 0) {
        if (pairedQKAdd) {
            sum += float2(out[col], out[s.outputs + col]);
        }
        out[col] = sum.x;
        out[s.outputs + col] = sum.y;
    }
}

// Write the compact cache once. The reconstructed products consume ordinary
// per-head queries, with the rotary band in the last 64 columns.
kernel void mla_stream_prepare(device const float *q [[buffer(0)]], device const float *compressed [[buffer(1)]],
    device const float *latent [[buffer(2)]], device const float *inv [[buffer(3)]], device half *cache [[buffer(4)]],
    device float *queries [[buffer(5)]], constant uint &pos [[buffer(6)]], constant float &posDiv [[buffer(7)]],
    uint3 id [[thread_position_in_grid]]) {
    uint col = id.x, head = id.y, row = id.z, position = pos + row;
    ulong entry = ulong(position) * 576, index = (ulong(row) * 16 + head) * 192;
    queries[index + col] = q[index + col];
    if (head == 0) {
        for (uint d = col; d < 512; d += 128) cache[entry + d] = half(latent[row * 512 + d]);
    }
    if (col < 32) {
        float angle = (float(position) / posDiv) * inv[col];
        float c = cos(angle), s = sin(angle);
        float a = q[index + 128 + col], b = q[index + 160 + col];
        queries[index + 128 + col] = a * c - b * s;
        queries[index + 160 + col] = b * c + a * s;
        if (head == 0) {
            a = compressed[row * 576 + 512 + col];
            b = compressed[row * 576 + 544 + col];
            cache[entry + 512 + col] = half(a * c - b * s);
            cache[entry + 544 + col] = half(b * c + a * s);
        }
    }
}

// Project the stored F16 latent using the existing absorbed-attention
// weights. K weights are [head, column, rank], V weights [head, rank, column].
kernel void mla_stream_project(device const half *cache [[buffer(0)]], device const float *wk [[buffer(1)]],
    device const float *wv [[buffer(2)]], device half *keys [[buffer(3)]], device half *values [[buffer(4)]],
    constant uint &rows [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 xy = fragment_position(lane);
    uint head = group.z, row = group.y * 32 + (sg / 2) * 16 + xy.x;
    uint col = (group.x % 2) * 64 + (sg % 2) * 32 + xy.y;
    bool key = group.x < 2;
    simdgroup_float8x8 accum[2][4];
    for (ushort r = 0; r < 2; r++)
        for (ushort c = 0; c < 4; c++) accum[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    #pragma clang loop unroll_count(2)
    for (uint d = 0; d < 512; d += 8) {
        simdgroup_float8x8 a[2];
        for (ushort r = 0; r < 2; r++) {
            uint src = min(row + r * 8, rows - 1);
            float2 pair = float2(*(device const half2 *)(cache + src * 576 + d + xy.y));
            a[r].thread_elements()[0] = pair.x;
            a[r].thread_elements()[1] = pair.y;
        }
        for (ushort c = 0; c < 4; c++) {
            uint column = col + c * 8;
            float2 pair;
            if (key) {
                uint i = (head * 128 + column) * 512 + d + xy.x;
                pair = float2(wk[i], wk[i + 512]);
            } else {
                uint i = (head * 512 + d + xy.x) * 128 + column;
                pair = *(device const float2 *)(wv + i);
            }
            simdgroup_float8x8 b;
            b.thread_elements()[0] = pair.x;
            b.thread_elements()[1] = pair.y;
            for (ushort r = 0; r < 2; r++) simdgroup_multiply_accumulate(accum[r][c], a[r], b, accum[r][c]);
        }
    }
    for (ushort r = 0; r < 2; r++) {
        uint dst = row + r * 8;
        if (dst >= rows) continue;
        uint entry = dst * 16 + head;
        for (ushort c = 0; c < 4; c++) {
            uint column = col + c * 8;
            half2 pair = half2(accum[r][c].thread_elements()[0], accum[r][c].thread_elements()[1]);
            if (key) {
                *(device half2 *)(keys + entry * 192 + column) = pair;
                if (column < 64)
                    *(device half2 *)(keys + entry * 192 + 128 + column) =
                        *(device const half2 *)(cache + dst * 576 + 512 + column);
            } else {
                *(device half2 *)(values + entry * 128 + column) = pair;
            }
        }
    }
}
