#include <metal_stdlib>
using namespace metal;

// Each SIMD group projects adjacent output channels of a selected expert.
// A lane handles one of the 32 eight-weight groups in a superblock.
constant ushort channels = IQ_CHANNELS;

struct IQShape {
    uint dim, hidden;
    float limit;
};

kernel void iq_gate_up(device const float *x [[buffer(0)]],
                       device const uchar *gate [[buffer(1)]],
                       device const uchar *up [[buffer(2)]],
                       device const ushort *grid [[buffer(3)]],
                       device const uint2 *routes [[buffer(4)]],
                       device float *out [[buffer(5)]],
                       constant IQShape &s [[buffer(6)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint col = (group.x * 2 + simd) * channels;
    const uint2 route = routes[group.y];
    const uint band = lane / 4, part = lane % 4;
    x += route.y * s.dim + lane * 8;
    const ulong offset = (ulong(route.x) * s.hidden + col) * (s.dim / 256) * 50;
    gate += offset;
    up += offset;
    float2 sums[channels] = {};
    for (uint i = 0; i < s.dim; i += 256, gate += 50, up += 50) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < channels; ++c) {
            float2 a = 0;
            #pragma clang loop unroll(full)
            for (ushort mat = 0; mat < 2; mat++) {
                device const uchar *w = (mat ? up : gate) + c * (s.dim / 256) * 50;
                ushort h = *(device const ushort *)(w + 34 + 2 * band);
                ushort index = w[2 + lane] | (((h >> (3 * part)) & 7) << 8);
                float scale = float(*(device const half *)w) * float(2 * ((h >> 12) & 7) + 1);
                float bias = (h & 0x8000) ? -1.125f : -0.875f;
                ushort packed = grid[index];
                float dot = 0;
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 8; j++)
                    dot += x[i + j] * (float((packed >> (2 * j)) & 3) + bias);
                a[mat] = scale * dot;
            }
            sums[c] += a;
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < channels; ++c) {
        float2 sum = simd_sum(sums[c]);
        if (!lane) {
            float g = min(sum.x, s.limit);
            out[group.y * s.hidden + col + c] = (g / (1.0f + exp(-g))) * clamp(sum.y, -s.limit, s.limit);
        }
    }
}

kernel void iq_down(device const float *x [[buffer(0)]],
                    device const uchar *down [[buffer(1)]],
                    device const float4 *grid [[buffer(2)]],
                    device const uint2 *routes [[buffer(3)]],
                    device float *out [[buffer(4)]],
                    constant IQShape &s [[buffer(5)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]],
                    ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint col = (group.x * 2 + simd) * channels;
    const uint band = lane / 4, part = lane % 4;
    x += group.y * s.hidden + lane * 8;
    down += (ulong(routes[group.y].x) * s.dim + col) * (s.hidden / 256) * 98;
    float sums[channels] = {};
    for (uint i = 0; i < s.hidden; i += 256, down += 98) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < channels; ++c) {
            device const uchar *w = down + c * (s.hidden / 256) * 98;
            // Superblocks align to two bytes, even for the 32-bit sign word.
            device const ushort *h = (device const ushort *)(w + 66 + band * 4);
            uint word = uint(h[0]) | (uint(h[1]) << 16);
            float scale = float(*(device const half *)w) * (float(word >> 28) + 0.5f) * 0.5f;
            uint signs = (word >> (7 * part)) & 127;
            signs |= (popcount(signs) & 1) << 7;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 2; j++) {
                float4 values = grid[w[2 + 2 * lane + j]];
                uint4 bits = (uint4(signs) >> (uint4(0,1,2,3) + 4u * j)) << 31;
                sums[c] += scale * dot(as_type<float4>(as_type<uint4>(values) ^ bits),
                                       *(device const float4 *)(x + i + 4 * j));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < channels; ++c) {
        float sum = simd_sum(sums[c]);
        if (!lane) out[group.y * s.dim + col + c] = sum;
    }
}
