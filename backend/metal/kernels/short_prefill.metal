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

// A Q4_K superblock encodes eight pairs of six-bit scales and minima in 12 bytes.
inline float2 q4_scale_min(device const uchar *s, ushort band, float d, float dmin) {
    uint scale = band < 4 ? s[band] & 63 : (s[band + 4] & 15) | ((s[band - 4] >> 6) << 4);
    uint min = band < 4 ? s[band + 4] & 63 : (s[band + 4] >> 4) | ((s[band] >> 6) << 4);
    return float2(d * scale, dmin * min);
}

inline half2 q6_pair(device const uchar *block, float d, ushort band, ushort part, ushort offset) {
    ushort quarter = band % 4;
    uchar2 low = *(device const uchar2 *)(block + 64 * (band / 4) + 32 * (quarter % 2) + offset);
    uchar2 high = *(device const uchar2 *)(block + 128 + 32 * (band / 4) + offset);
    uchar2 q = ((low >> (4 * (quarter / 2))) & 15) | (((high >> (2 * quarter)) & 3) << 4);
    float scale = d * ((device const char *)(block + 192))[2 * band + part / 2];
    return half2(scale * float2(short2(q) - 32));
}

kernel void quant_prefill(device const half2 *x [[buffer(0)]],
                          device const uchar *weights [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          constant Shape &s [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          ushort simd [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    uint firstRow = 8 * (2 * group + simd);
    if (firstRow >= s.outputs) return;
    uint row = firstRow + pos.x;
    uint blocks = s.inputs / 256;
    uint bytes = q6 ? 210 : 144;
    device const uchar *block = weights + ulong(row) * blocks * bytes;
    float2 sum[4] = {};

    for (uint b = 0; b < blocks; b++, block += bytes) {
        float d = *(device const half *)(block + (q6 ? 208 : 0));
        float dmin = q6 ? 0 : float(*(device const half *)(block + 2));
        #pragma clang loop unroll(full)
        for (ushort band = 0; band < 8; band++) {
            float2 params = q6 ? float2(0) : q4_scale_min(block + 4, band, d, dmin);
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; part++) {
                ushort offset = 8 * part + pos.y;
                half2 pair;
                if (q6) {
                    pair = q6_pair(block, d, band, part, offset);
                } else {
                    uchar2 q = *(device const uchar2 *)(block + 16 + 32 * (band / 2) + offset);
                    q = (q >> (4 * (band % 2))) & 15;
                    pair = half2(params.x * float2(q) - params.y);
                }
                simdgroup_half8x8 w;
                w.thread_elements()[0] = pair.x;
                w.thread_elements()[1] = pair.y;
                uint kTile = b * 32 + band * 4 + part;
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < tokenTiles; t++) {
                    half2 activation = x[(kTile * tokenTiles + t) * 32 + lane];
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = activation.x;
                    a.thread_elements()[1] = activation.y;
                    // Match the f16 MPS projection: half-precision eight-term dot,
                    // then add each partial in input order at float precision.
                    auto dot = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
                    simdgroup_multiply_accumulate(dot, w, a, dot);
                    sum[t] += float2(dot.thread_elements()[0], dot.thread_elements()[1]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (ushort t = 0; t < tokenTiles; t++) {
        uint token = 8 * t + pos.y;
        if (token < s.tokens) out[ulong(token) * s.outputs + row] = float(half(sum[t].x));
        if (token + 1 < s.tokens) out[ulong(token + 1) * s.outputs + row] = float(half(sum[t].y));
    }
}
