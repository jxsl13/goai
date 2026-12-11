#include <metal_stdlib>
using namespace metal;

constant ushort quantFormat [[function_constant(0)]];

struct QuantExpansion {
    uint inputs, outputs, stride, columnOffset;
};

inline uint legacy_q5_high_bits(device const uchar *w) {
    const ushort2 words = *(device const packed_ushort2 *)w;
    return uint(words.x) | (uint(words.y) << 16);
}

kernel void quant_legacy_q5_matvec(device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant int *shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint k = shape[1], n = shape[2], row = group.y, col = 4 * group.x + 2 * simd;
    if (col >= n) return;
    const bool affine = quantFormat == 7;
    const uint blockBytes = affine ? 24 : 22, header = affine ? 4 : 2;
    const uint blocks = k / 32, offset = 4 * (lane % 4);
    const uint4 shift = offset + uint4(0, 1, 2, 3);
    device const float *input = x + ulong(row) * k + offset;
    device const uchar *rows = weights + ulong(col) * blocks * blockBytes;
    float2 sum = 0.0f;
    for (uint block = lane / 4; block < blocks; block += 8) {
        device const float4 *values = (device const float4 *)(input + block * 32);
        const float4 lo = values[0], hi = values[4];
        #pragma clang loop unroll(full)
        for (uint channel = 0; channel < 2; channel++) {
            if (col + channel >= n) break;
            device const uchar *w = rows + (channel * blocks + block) * blockBytes;
            const float scale = *(device const half *)w;
            const uint high = legacy_q5_high_bits(w + header);
            const uint4 packed = uint4(*(device const packed_uchar4 *)(w + header + 4 + offset));
            const float4 a = float4((packed & 15) | (((uint4(high) >> shift) & 1) << 4));
            const float4 b = float4((packed >> 4) | (((uint4(high) >> (shift + 16)) & 1) << 4));
            if (affine) {
                const float minimum = *(device const half *)(w + 2);
                sum[channel] += dot(lo, scale * a + minimum) + dot(hi, scale * b + minimum);
            } else {
                sum[channel] = fma(scale, dot(lo, a - 16.0f) + dot(hi, b - 16.0f), sum[channel]);
            }
        }
    }
    const float2 total = float2(simd_sum(sum.x), simd_sum(sum.y));
    if (lane == 0) {
        out[ulong(row) * n + col] = total.x;
        if (col + 1 < n) out[ulong(row) * n + col + 1] = total.y;
    }
}

// Decode one 32-value band per thread. Simultaneous stores write adjacent
// columns of the transposed dense [K,N] matrix.
kernel void quant_expand_f16(device const uchar *weights [[buffer(0)]],
    device half *expanded [[buffer(1)]], constant QuantExpansion &s [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint column = 32 * group.x + lane;
    if (column < s.outputs) {
        const uint band = group.y;
        const ulong dest = ulong(32 * band) * s.stride + s.columnOffset + column;
        if (quantFormat == 13) {
            const uint block = band / 8, sub = band % 8;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 256) + block) * 176;
            const float d = *(device const half *)w;
            const float dmin = *(device const half *)(w + 2);
            device const uchar *scales = w + 4;
            const uchar scale = sub < 4 ? scales[sub] & 63 :
                (scales[sub + 4] & 15) | ((scales[sub - 4] >> 6) << 4);
            const uchar minimum = sub < 4 ? scales[sub + 4] & 63 :
                (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
            const float factor = d * scale, offset = dmin * minimum;
            for (uint j = 0; j < 32; j++) {
                uchar low = (w[48 + 32 * (sub / 2) + j] >> (4 * (sub % 2))) & 15;
                uchar high = ((w[16 + j] >> sub) & 1) << 4;
                expanded[dest + ulong(j) * s.stride] = half(factor * (low | high) - offset);
            }
        } else if (quantFormat == 6 || quantFormat == 7) {
            const bool affine = quantFormat == 7;
            const uint bytes = affine ? 24 : 22, header = affine ? 4 : 2;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 32) + band) * bytes;
            const float d = *(device const half *)w;
            const uint high = legacy_q5_high_bits(w + header);
            const float minimum = affine ? float(*(device const half *)(w + 2)) : 0.0f;
            for (uint j = 0; j < 32; j++) {
                const uchar packed = w[header + 4 + j % 16];
                const int code = int(((packed >> (4 * (j / 16))) & 15) | (((high >> j) & 1) << 4));
                const float value = affine ? d * code + minimum : d * (code - 16);
                expanded[dest + ulong(j) * s.stride] = half(value);
            }
        } else {
            const uint bytes = quantFormat == 8 ? 34 : 18;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 32) + band) * bytes;
            const float d = *(device const half *)w;
            for (uint j = 0; j < 32; j++) {
                const int value = quantFormat == 8 ? int(as_type<char>(w[2 + j])) :
                    int((w[2 + j % 16] >> (4 * (j / 16))) & 15) - 8;
                expanded[dest + ulong(j) * s.stride] = half(d * value);
            }
        }
    }
}
