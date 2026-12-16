#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant ushort tokenTiles [[function_constant(0)]];
constant bool q6 [[function_constant(1)]];

// A lane owns two adjacent columns of an Apple GPU 8x8 matrix fragment.
// Return the row and the first column in that fragment. See MLX's BaseMMAFrag
// in mlx/backend/metal/kernels/steel/gemm/mma.h for the Apple lane layout.
inline ushort2 fragment_position(ushort lane) {
    return ushort2(4 * (lane / 16) + (lane / 2) % 4,
                   4 * ((lane / 8) % 2) + 2 * (lane % 2));
}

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

// Store four adjacent activation tiles as one 16-byte load per lane.
kernel void pack_prefill_quad(device const float *x [[buffer(0)]],
    device uint4 *packed [[buffer(1)]], constant Shape &s [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    ushort2 pos = fragment_position(id % 32);
    uint groups = (s.tokens + 31) / 32;
    uint k = 8 * (id / 32 / groups) + pos.x;
    uint m = 32 * ((id / 32) % groups) + pos.y;
    uint4 values;
    #pragma clang loop unroll(full)
    for (ushort part = 0; part < 4; part++) {
        uint r = m + 8 * part;
        values[part] = as_type<uint>(half2(r < s.tokens ? x[r * s.inputs + k] : 0,
            r + 1 < s.tokens ? x[(r + 1) * s.inputs + k] : 0));
    }
    packed[id] = values;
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

// Qwen recurrent gates are narrow Q8_0 projections. Assign a SIMD
// group to each 8x8 output tile, keeping the expanded half-dot order.
kernel void q8_gate(device const half2 *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device float *out [[buffer(2)]], constant Shape &s [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    uint row = group.x * 8 + pos.x;
    uint token = group.y * 8 + pos.y;
    // The narrow gate pipeline is selected only for 4096 input channels.
    constexpr uint blocks = 4096 / 32;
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

inline float2 unpack_q6_pair(ushort low, ushort high, ushort quarter, float scale) {
    // Decode both values with one word mask while keeping each result in its byte.
    ushort q = ((low >> (4 * (quarter / 2))) & 0x0f0f) | (((high >> (2 * quarter)) & 0x0303) << 4);
    return scale * (float2(as_type<uchar2>(q)) - 32.f);
}

inline float2 q6_pair(device const uchar *block, float d, ushort band, ushort part, ushort offset) {
    ushort quarter = band % 4;
    ushort low = *(device const ushort *)(block + 64 * (band / 4) + 32 * (quarter % 2) + offset);
    ushort high = *(device const ushort *)(block + 128 + 32 * (band / 4) + offset);
    float scale = d * ((device const char *)(block + 192))[2 * band + part / 2];
    return unpack_q6_pair(low, high, quarter, scale);
}

constant ushort projectionQuant [[function_constant(15)]];
constant bool singleQ5 [[function_constant(24)]];

template<typename T, typename V, bool packedHalf>
inline void project_qk(device const V *x, device const uchar *weight, device float *out,
    constant Shape &s, uint group, ushort simd, ushort lane) {
    ushort2 pos = fragment_position(lane);
    uint row = ((singleQ5 ? 1 : 2) * group + simd) * 8 + pos.x;
    uint blocks = s.inputs / 256;
    bool q6 = projectionQuant == 14;
    bool q5 = projectionQuant == 13;
    uint bytes = q6 ? 210 : q5 ? 176 : 144;
    device const uchar *block = weight + ulong(min(row, s.outputs-1)) * blocks * bytes;
    simdgroup_float8x8 sums[8];
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; ++t)
        sums[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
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
                bool triple = q5 && packedHalf && tokenTiles == 3;
                uint4 quad;
                if (triple) quad = ((device const uint4 *)x)[tile * 32 + lane];
                bool paired = singleQ5 && tokenTiles % 2 == 0;
                half4 pair;
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < tokenTiles; ++t) {
                    uint offset = packedHalf ? tile * tokenTiles + t : t * (s.inputs / 8) + tile;
                    if (paired && (t & 1) == 0)
                        pair = ((device const half4 *)x)[offset / 2 * 32 + lane];
                    V activation = triple ? V(as_type<half2>(quad[t])) :
                        paired ? V(t % 2 == 0 ? pair.xy : pair.zw) : x[offset * 32 + lane];
                    a.thread_elements()[0] = activation.x;
                    a.thread_elements()[1] = activation.y;
                    simdgroup_multiply_accumulate(sums[t], w, a, sums[t]);
                }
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

kernel void qk_projection_matrix(device const float2 *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]], device float *out [[buffer(2)]],
    constant Shape &s [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    project_qk<float, float2, false>(x, weight, out, s, group, simd, lane);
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

// Each group processes one slice of the packed activation buffer.
// The smaller Q/K/V segments share one dispatch and reuse each decoded weight across the batch.
template<bool sixBit>
inline void project_tile(device const half2 *x, device const uchar *weights,
                         device float *out, constant Shape &s, uint outputRow,
                         uint weightRow, uint tileGroup, ushort lane, ushort tiles, bool ragged = false, bool wideSum = false) {
    ushort2 pos = fragment_position(lane);
    uint row = outputRow + pos.x;
    uint firstTile = tileGroup * tiles;
    // Reuse high words for single tiles, mapped triples and four-tile batches or slices.
    bool reuseQ6High = sixBit && (tokenTiles == 1 || tokenTiles == 4 || tiles == 4 ||
                                  (wideSum && tokenTiles == 3));
    uint blocks = s.inputs / 256;
    uint bytes = sixBit ? 210 : 144;
    uint sourceRow = ragged ? min(row, s.outputs-1) : weightRow + pos.x;
    device const uchar *block = weights + ulong(sourceRow) * blocks * bytes;
    simdgroup_float8x8 sum[6];
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tiles; t++)
        sum[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    for (uint b = 0; b < blocks; b++, block += bytes) {
        float d = *(device const half *)(block + (sixBit ? 208 : 0));
        float dmin = sixBit ? 0 : float(*(device const half *)(block + 2));
        ushort highBits[4];
        #pragma clang loop unroll(full)
        for (ushort bandPair = 0; bandPair < 4; bandPair++) {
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
            if (!sixBit) {
                #pragma clang loop unroll(full)
                for (ushort part = 0; part < 4; part++) {
                    packed[part] = *(device const ushort *)(block + 16 + 32 * bandPair + 8 * part + pos.y);
                }
            }
            #pragma clang loop unroll(full)
            for (ushort nibble = 0; nibble < 2; nibble++) {
                ushort band = 2 * bandPair + nibble;
                float2 params = sixBit ? float2(0) : q4_scale_min(block + 4, band, d, dmin);
                // Keep both high nibbles in place. Scaling the band once
                // by 2^-4 saves a shift for each of its four word pairs.
                if (!sixBit && nibble) params.x *= 0.0625f;
                #pragma clang loop unroll(full)
                for (ushort part = 0; part < 4; part++) {
                    half2 pair;
                    if (reuseQ6High) {
                        ushort low = *(device const ushort *)(block + 64 * (bandPair / 2) + 32 * nibble + 8 * part + pos.y);
                        float scale = d * ((device const char *)(block + 192))[2 * band + part / 2];
                        pair = half2(unpack_q6_pair(low, highBits[part], band % 4, scale));
                    } else if (sixBit) {
                        pair = half2(q6_pair(block, d, band, part, 8 * part + pos.y));
                    } else {
                        ushort q = packed[part] & (nibble ? 0xf0f0 : 0x0f0f);
                        pair = half2(params.x * float2(as_type<uchar2>(q)) - params.y);
                    }
                    simdgroup_half8x8 w;
                    w.thread_elements()[0] = pair.x;
                    w.thread_elements()[1] = pair.y;
                    uint kTile = b * 32 + band * 4 + part;
                    bool triple = wideSum && tokenTiles == 3;
                    bool packedTiles = triple || (wideSum && tokenTiles % 2 == 0);
                    half4 activations[2];
                    if (triple || (packedTiles && tiles == 4)) {
                        uint group = triple ? kTile : (kTile * tokenTiles + firstTile) / 4;
                        uint4 v = ((device const uint4 *)x)[group * 32 + lane];
                        activations[0] = as_type<half4>(v.xy);
                        activations[1] = as_type<half4>(v.zw);
                    } else if (packedTiles) {
                        uint base = (kTile * tokenTiles + firstTile) / 2;
                        #pragma clang loop unroll(full)
                        for (ushort p = 0; p < tiles / 2; p++)
                            activations[p] = ((device const half4 *)x)[(base + p) * 32 + lane];
                    }
                    #pragma clang loop unroll(full)
                    for (ushort t = 0; t < tiles; t++) {
                        half2 activation = packedTiles ? (t % 2 == 0 ? activations[t/2].xy : activations[t/2].zw) :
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
                }
            }
        }
    }

    if (ragged && row >= s.outputs) return;
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tiles; t++) {
        uint token = 8 * (firstTile + t) + pos.y;
        float2 pair(sum[t].thread_elements()[0], sum[t].thread_elements()[1]);
        if (!wideSum) pair = float2(half2(pair));
        if (token < s.tokens) out[ulong(token) * s.outputs + row] = pair.x;
        if (token + 1 < s.tokens) out[ulong(token + 1) * s.outputs + row] = pair.y;
    }
}

kernel void quant_prefill(device const half2 *x [[buffer(0)]],
                          device const uchar *weights [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant Shape &s [[buffer(3)]],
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
    if (q6) {
        project_tile<true>(x, weights, out, s, row, row, tokenSlice, lane, prefillSliceTiles, raggedPrefill, floatPrefillSum);
    } else {
        project_tile<false>(x, weights, out, s, row, row, tokenSlice, lane, prefillSliceTiles, raggedPrefill, floatPrefillSum);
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

constant bool halfKV [[function_constant(2)]];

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

// The score kernel writes only visible keys. Normalize each head row and
// fill its masked suffix with zeros before the dense value projection.
kernel void shared_cache_softmax(device float *scores [[buffer(0)]],
    constant uint *p [[buffer(1)]], uint group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    uint sq = p[0], sk = p[1], heads = p[2];
    uint row = group * 4 + simd;
    if (row >= sq * heads) return;
    uint end = sk - sq + row / heads + 1;
    device float *data = scores + ulong(row) * sk;
    float peak = -INFINITY;
    for (uint j = lane; j < end; j += 32) peak = max(peak, data[j]);
    peak = simd_max(peak);
    float mass = 0.f;
    for (uint j = lane; j < end; j += 32) {
        float e = exp(data[j] - peak);
        mass += e;
        data[j] = e;
    }
    float inv = 1.f / simd_sum(mass);
    for (uint j = lane; j < sk; j += 32) data[j] = j < end ? data[j] * inv : 0.f;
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

constant bool largeFlashTile [[function_constant(3)]];
constant bool alignedFlashTile [[function_constant(4)]];
constant bool orderedFlashTile [[function_constant(5)]];
constant ushort flashHead [[function_constant(11)]];
constant bool q8FlashKV [[function_constant(13)]];
constant ushort cachedFlashGroup [[function_constant(18)]];
constant bool bandedFlash [[function_constant(22)]];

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
// lane reads a half2 without padding. Products and softmax remain float32.
template <typename Cache, ushort dim, ushort Rows, ushort Keys, bool Ordered, bool Paged>
inline void flash_tile(device const float *q, device const uchar *k,
                       device const uchar *v, device float *out,
                       constant FlashShape &s, threadgroup Cache *shared,
                       uint3 group, ushort tid, ushort sg, ushort lane,
                       device const FlashKVSlab *slabs, device const uint *table) {
    constexpr ushort strideK = Keys + 4, strideV = dim + 4;
    constexpr ushort threads = Rows * 4;
    ushort2 xy = fragment_position(lane);
    ushort reuse = max(ushort(1), cachedFlashGroup);
    ushort rowsPerHead = Rows / reuse, groupsPerHead = rowsPerHead / 8;
    uint head = group.x * reuse + sg / groupsPerHead;
    uint first = group.y * rowsPerHead;
    uint row = first + (sg % groupsPerHead) * 8 + xy.x;
    uint kvWidth = s.kvHeads * dim;
    uint kvOffset = (head / (s.heads / s.kvHeads)) * dim;
    simdgroup_float8x8 query[dim / 8], accum[dim / 8];
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < dim / 8; d++) {
        float2 pair = 0;
        if (alignedFlashTile || row < s.queries) {
            pair = *(device const float2 *)(q + ulong(row) * s.queryStride + head * dim + d * 8 + xy.y);
        }
        query[d].thread_elements()[0] = pair.x;
        query[d].thread_elements()[1] = pair.y;
        accum[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }

    uint prefix = s.keys - s.queries;
    uint visible = s.causal ? prefix + min(first + rowsPerHead, s.queries) : s.keys;
    uint blocks = (s.keys + Keys - 1) / Keys;
    uint begin = uint(ulong(blocks) * group.z / s.parts) * Keys;
    uint end = min(visible, uint(ulong(blocks) * (group.z + 1) / s.parts) * Keys);
    if (bandedFlash) {
        // Skip key tiles entirely outside the symmetric query band.
        begin = max(begin, (first - min(first, s.radius)) / Keys * Keys);
        end = min(end, first + rowsPerHead + s.radius);
    }
    float peak = -INFINITY, sum = 0.f;
    float scale = s.scale * (Ordered ? 1.f : 1.4426950408889634f); // log2(e)
    for (uint j0 = begin; j0 < end; j0 += Keys) {
        for (ushort e = tid; e < Keys * dim / 4; e += threads) {
            // Spread neighboring lanes over four key rows for the transpose.
            ushort t = cachedFlashGroup ? (e / dim) * 4 + e % 4 : e / (dim / 4);
            ushort d = cachedFlashGroup ? e / 4 % (dim / 4) * 4 : e % (dim / 4) * 4;
            vec<Cache, 4> keys = 0;
            if (alignedFlashTile || j0 + t < s.keys)
                keys = flash_load_kv<Paged, false>(k, j0 + t, kvWidth, kvOffset + d, s.quantizedValues, shared, slabs, table);
            ushort step = cachedFlashGroup ? 8 : strideK;
            uint index = cachedFlashGroup ? (d / 8 * (Keys / 8) + t / 8) * 64 + (d % 8) * 8 + t % 8 : d * strideK + t;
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
                uint index = cachedFlashGroup ? (d * (Keys / 8) + b) * 64 + xy.x * 8 + xy.y
                                              : (d * 8 + xy.x) * strideK + b * 8 + xy.y;
                float2 pair = float2(*(threadgroup vec<Cache, 2> *)(shared + index));
                simdgroup_float8x8 keys;
                keys.thread_elements()[0] = pair.x;
                keys.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(scores[b], query[d], keys, scores[b]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort e = tid; e < Keys * dim / 4; e += threads) {
            ushort t = e / (dim / 4), d = (e % (dim / 4)) * 4;
            vec<Cache, 4> vals = 0;
            if (alignedFlashTile || j0 + t < s.keys)
                vals = flash_load_kv<Paged, true>(v, j0 + t, kvWidth, kvOffset + d, s.quantizedValues, shared, slabs, table);
            uint index = cachedFlashGroup ? (t / 8 * (dim / 8) + d / 8) * 64 + (t % 8) * 8 + d % 8
                                          : t * strideV + d;
            *(threadgroup vec<Cache, 4> *)(shared + index) = vals;
        }

        bool edge = (bandedFlash && (j0 + s.radius < first + rowsPerHead - 1 || j0 + Keys > first + s.radius + 1)) ||
                    (!alignedFlashTile && j0 + Keys > s.keys) || (s.causal && j0 + Keys > prefix + first + 1);
        float next = peak;
        #pragma clang loop unroll(full)
        for (ushort b = 0; b < Keys / 8; b++) {
            float2 val = float2(scores[b].thread_elements()[0], scores[b].thread_elements()[1]) * scale;
            if (edge) {
                uint j = j0 + b * 8 + xy.y;
                if (bandedFlash && abs(int(j) - int(row)) > s.radius) val.x = -INFINITY;
                if (bandedFlash && abs(int(j + 1) - int(row)) > s.radius) val.y = -INFINITY;
                if ((!alignedFlashTile && j >= s.keys) || (s.causal && j > prefix + row)) val.x = -INFINITY;
                if ((!alignedFlashTile && j + 1 >= s.keys) || (s.causal && j + 1 > prefix + row)) val.y = -INFINITY;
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
        for (ushort d = 0; d < dim / 8; d++) {
            accum[d].thread_elements()[0] *= factor;
            accum[d].thread_elements()[1] *= factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < dim / 8; d++) {
            #pragma clang loop unroll(full)
            for (ushort b = 0; b < Keys / 8; b++) {
                uint index = cachedFlashGroup ? (b * (dim / 8) + d) * 64 : b * 8 * strideV + d * 8;
                simdgroup_float8x8 vals = flash_value_tile(shared + index, cachedFlashGroup ? 8 : strideV, xy);
                simdgroup_multiply_accumulate(accum[d], scores[b], vals, accum[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (alignedFlashTile || row < s.queries) {
        ulong index = (ulong(group.z) * s.queries + row) * s.heads + head;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < dim / 8; d++) {
            float2 val = float2(accum[d].thread_elements()[0], accum[d].thread_elements()[1]);
            if (s.parts == 1) val = sum > 0.f ? val / sum : float2(0);
            *(device float2 *)(out + index * dim + d * 8 + xy.y) = val;
        }
        if (s.parts > 1 && xy.y == 0) {
            ulong count = ulong(s.parts) * s.queries * s.heads;
            *(device float2 *)(out + count * dim + index * 2) = float2(peak, sum);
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
    flash_attention<false>(q,k,v,out,s,shared,group,tid,sg,lane,nullptr,nullptr);
}

kernel void m2_flash_paged_attention(device const float *q [[buffer(0)]], device const FlashKVSlab *slabs [[buffer(1)]],
    device const uint *table [[buffer(2)]], device float *out [[buffer(3)]], constant FlashShape &s [[buffer(4)]],
    threadgroup float *shared [[threadgroup(0)]], uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    flash_attention<true>(q,nullptr,nullptr,out,s,shared,group,tid,sg,lane,slabs,table);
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

// One SIMD group handles a rectangular array of 8x8 result fragments.
// Short output dimensions leave few independent tiles. SIMD groups within a threadgroup can
// split the inner dimension and sum their partials in threadgroup memory.
constant ushort denseTile [[function_constant(6)]];
// Layout 0 has arbitrary strides and tails. Layouts 1 and 2 can load
// aligned pairs, with 2 covering complete tiles. Layout 3 has padded
// inputs and writes only the logical output rectangle.
constant ushort denseLayout [[function_constant(7)]];
constant bool denseAdd [[function_constant(8)]];
constant ushort denseParts [[function_constant(9)]];

struct DenseShape {
    uint m, k, n, bStride;
};

// Each SIMD group reads four adjacent weight columns across eight input
// rows. Groups split the inner dimension to keep the narrow grid occupied.
kernel void dense_matvec_narrow(device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
    constant DenseShape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint columns = 4;
    constexpr uint groups = 16;
    uint col = group.x * columns + lane % columns;
    float sum = 0.0f;
    for (uint k = tid / columns; k < s.k; k += groups * 32 / columns) {
        sum = fma(x[group.y*s.k+k], w[k * s.bStride + col], sum);
    }
    for (ushort distance = columns; distance < 32; distance *= 2) {
        sum += simd_shuffle_xor(sum, distance);
    }
    threadgroup float partials[groups * columns];
    if (lane < columns) partials[simd * columns + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        sum = partials[lane] + partials[lane + 32];
        for (ushort distance = columns; distance < 32; distance *= 2) {
            sum += simd_shuffle_xor(sum, distance);
        }
        if (lane < columns) out[group.y*s.n+col] = sum;
    }
}

struct RMSNormMatVecShape {
    uint width, outputs;
    float eps;
};

// The narrow projection and the squared inputs cover the same K positions.
// The first group also writes the normalized row for sibling projections.
kernel void rmsnorm_f32_matvec(device const float *x [[buffer(0)]], device const float *gain [[buffer(1)]],
    device const float *w [[buffer(2)]], device float *normalized [[buffer(3)]],
    device float *out [[buffer(4)]], constant RMSNormMatVecShape &s [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort threads = 512, columns = 4;
    uint col = group * columns + lane % columns;
    float2 totals = 0;
    for (uint i = tid / columns; i < s.width; i += threads / columns) {
        float v = x[i];
        totals.x = fma(v, v, totals.x);
        totals.y = fma(v * gain[i], w[i * s.outputs + col], totals.y);
    }
    for (ushort step = columns; step < 32; step *= 2)
        totals += simd_shuffle_xor(totals, step);

    threadgroup float squaresBySubgroup[threads / 32];
    threadgroup float dotBySubgroup[threads / 32 * columns];
    if (lane == 0) squaresBySubgroup[sg] = totals.x;
    if (lane < columns) dotBySubgroup[sg * columns + lane] = totals.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0 && tid >= columns) return;
    float totalSquares = 0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < threads / 32; ++i) totalSquares += squaresBySubgroup[i];
    float scale = rsqrt(totalSquares / float(s.width) + s.eps);
    if (group == 0)
        for (uint i = tid; i < s.width; i += threads) normalized[i] = x[i] * scale * gain[i];
    if (tid < columns) {
        float sum = 0;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < threads / 32; ++i) sum += dotBySubgroup[i * columns + tid];
        out[col] = sum * scale;
    }
}

template<ushort Rows, ushort Cols, bool TailK>
inline void dense_inner(device const float *a, device const float *b, constant DenseShape &s,
                        uint row, uint col, ushort2 xy, uint j,
                        thread simdgroup_float8x8 (&sums)[Rows][Cols]) {
    simdgroup_float8x8 left[Rows], right[Cols];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        // Extra rows in the last tile can read any live row. Their
        // results are discarded at the store.
        uint y = row + 8 * r + xy.x;
        uint base = (denseLayout >= 2 ? y : min(y, s.m - 1)) * s.k;
        uint inner = j + xy.y;
        float2 v;
        if (denseLayout != 0) v = *(device const float2 *)(a + base + inner);
        else if (!TailK) v = float2(*(device const packed_float2 *)(a + base + inner));
        else v = float2(inner < s.k ? a[base + inner] : 0.f,
                        inner + 1 < s.k ? a[base + inner + 1] : 0.f);
        left[r].thread_elements()[0] = v.x;
        left[r].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < Cols; c++) {
        uint base = (j + xy.x) * s.bStride;
        uint x = col + 8 * c;
        float2 v = 0;
        if (denseLayout != 0) v = *(device const float2 *)(b + base + (denseLayout >= 2 ? x : min(x, s.n - 8)) + xy.y);
        else if (!TailK || j + xy.x < s.k) {
            x += xy.y;
            if (col + 8 * (c + 1) <= s.n) v = float2(*(device const packed_float2 *)(b + base + x));
            else v = float2(x < s.n ? b[base + x] : 0.f, x + 1 < s.n ? b[base + x + 1] : 0.f);
        }
        right[c].thread_elements()[0] = v.x;
        right[c].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++)
            simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]);
    }
}

template<ushort Rows, ushort Cols>
inline void dense_tile(device const float *a, device const float *b, device float *out,
                       constant DenseShape &s, threadgroup float2 *partials,
                       uint3 group, ushort simd, ushort lane) {
    uint row = group.y * (8 * Rows);
    uint col = (denseParts > 1 ? group.x : group.x * 2 + simd) * (8 * Cols);
    uint part = denseParts > 1 ? simd : 0;
    if (col >= s.n) return;
    ushort2 xy = fragment_position(lane);
    simdgroup_float8x8 sums[Rows][Cols];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++) sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }

    uint tiles = (s.k + 7) / 8;
    uint begin = (tiles * part / denseParts) * 8;
    uint end = (tiles * (part + 1) / denseParts) * 8;
    uint fullEnd = denseLayout != 0 ? end : min(end, s.k & ~7u);
    #pragma clang loop unroll_count(2)
    for (uint j = begin; j < fullEnd; j += 8)
        dense_inner<Rows, Cols, false>(a, b, s, row, col, xy, j, sums);
    if (denseLayout == 0 && fullEnd < end)
        dense_inner<Rows, Cols, true>(a, b, s, row, col, xy, fullEnd, sums);

    if (denseParts > 1) {
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < Rows; r++) {
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < Cols; c++) {
                uint index = ((part * Rows + r) * Cols + c) * 32 + lane;
                partials[index] = float2(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        uint y = row + 8 * r + xy.x;
        if (denseLayout != 2 && y >= s.m) continue;
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++) {
            uint x = col + 8 * c + xy.y;
            if (denseLayout != 2 && x >= s.n) continue;
            device float *dst = out + y * s.n + x;
            float2 v(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
            if (denseParts > 1) {
                v = 0;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < denseParts; i++) v += partials[((i * Rows + r) * Cols + c) * 32 + lane];
            }
            if (denseLayout == 1 || denseLayout == 2) {
                if (denseAdd) v += *(device const float2 *)dst;
                *(device float2 *)dst = v;
            } else {
                dst[0] = denseAdd ? dst[0] + v.x : v.x;
                if (x + 1 < s.n) dst[1] = denseAdd ? dst[1] + v.y : v.y;
            }
        }
    }
}

kernel void dense_matmul(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                         device float *out [[buffer(2)]], constant DenseShape &s [[buffer(3)]],
                         threadgroup float2 *partials [[threadgroup(0)]],
                         uint3 group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (denseTile == 0) dense_tile<1,1>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 1) dense_tile<1,2>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 2) dense_tile<2,2>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 3) dense_tile<4,4>(a, b, out, s, partials, group, simd, lane);
    else dense_tile<4,8>(a, b, out, s, partials, group, simd, lane);
}

// A SIMD group accumulates a 32-by-64 output tile in float32.
// Keep the paired half loads contiguous in the matrix fragment layout.
kernel void prefill_half_matmul(device const half *a [[buffer(0)]],
    device const half *b [[buffer(1)]], device half *out [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort rows = 4, columns = 8;
    uint k = shape.x, n = shape.y;
    uint row = group.y * (rows * 8), col = (group.x * 2 + simd) * (columns * 8);
    ushort2 xy = fragment_position(lane);
    simdgroup_float8x8 sums[rows][columns];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < columns; ++c)
            sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    for (uint base = 0; base < k; base += 16) {
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 2; ++part) {
            uint j = base + 8 * part;
            simdgroup_half8x8 left[rows], right[columns];
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < rows; ++r) {
                half2 pair = *(device const half2 *)(a + (row + 8*r + xy.x)*k + j + xy.y);
                left[r].thread_elements()[0] = pair.x;
                left[r].thread_elements()[1] = pair.y;
            }
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < columns; ++c) {
                half2 pair = *(device const half2 *)(b + (j + xy.x)*n + col + 8*c + xy.y);
                right[c].thread_elements()[0] = pair.x;
                right[c].thread_elements()[1] = pair.y;
            }
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < rows; ++r) {
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < columns; ++c)
                    simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < columns; ++c) {
            simdgroup_half8x8 tileOut;
            tileOut.thread_elements()[0] = half(sums[r][c].thread_elements()[0]);
            tileOut.thread_elements()[1] = half(sums[r][c].thread_elements()[1]);
            simdgroup_store(tileOut, out + (row + 8*r)*n + col + 8*c, n);
        }
    }
}

struct DensePackShape {
    uint m, k, n, bStride, paddedRows, paddedInner, paddedCols;
};

// A single dispatch packs both operands. Every thread writes one aligned
// float4, including zeros for the extra inner elements and output lanes.
kernel void dense_pack(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                       device float4 *packedA [[buffer(2)]], device float4 *packedB [[buffer(3)]],
                       constant DensePackShape &s [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint aVectors = s.paddedRows * s.paddedInner / 4;
    bool right = id >= aVectors;
    uint offset = 4 * (right ? id - aVectors : id);
    uint pitch = right ? s.paddedCols : s.paddedInner;
    uint row = offset / pitch, col = offset % pitch;
    uint height = right ? s.k : s.m, width = right ? s.n : s.k;
    device const float *source = right ? b : a;
    float4 value = 0;
    if (row < height) {
        uint base = row * (right ? s.bStride : s.k) + col;
        if (col + 3 < width) value = float4(*(device const packed_float4 *)(source + base));
        else {
            for (ushort i = 0; i < 4; i++) if (col + i < width) value[i] = source[base + i];
        }
    }
    if (right) packedB[id - aVectors] = value;
    else packedA[id] = value;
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
