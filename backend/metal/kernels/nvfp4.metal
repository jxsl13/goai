#include <metal_stdlib>
using namespace metal;

constant float nvfp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float nvfp4_half_scale(uint code) {
    uint exponent = (code >> 3) & 15u;
    uint mantissa = code & 7u;
    uint significand = exponent == 0 ? 2u * mantissa : 8u + mantissa;
    // The UE4M3 scale is halved for the doubled E2M1 table.
    return code == 127u ? 0.0f : float(significand) * as_type<float>((116u + exponent) << 23);
}

inline float2 nvfp4_pair(device const uint *weight, ushort lane) {
    uint scaleShift = 8 * (lane / 8);
    float scale = nvfp4_half_scale((weight[0] >> scaleShift) & 255u);
    uint packed = (weight[1 + lane / 4] >> (8 * (lane & 3))) & 255u;
    return float2(nvfp4Values[packed & 15u], nvfp4Values[packed >> 4]) * scale;
}

inline float2 nvfp4_input_pair(device const float *input, ushort lane) {
    uint first = 16 * (lane / 8) + lane % 8;
    return float2(input[first], input[first + 8]);
}

// One lane reads one packed byte from each 36-byte block. Its low and high
// nibbles address the two halves of the same sixteen-weight scale group.
kernel void qmatmul_nvfp4(device const float *x [[buffer(0)]],
                        device const uint *w [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant int *shape [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint k = uint(shape[1]), n = uint(shape[2]);
    uint column = 2 * group.x + simdgroup;
    if (column >= n) return;

    uint blocks = k / 64;
    device const uint *weight = w + ulong(column) * blocks * 9;
    device const float *input = x + ulong(group.y) * k;
    float2 sum = 0;
    for (uint b = 0; b < blocks; b++) {
        sum += nvfp4_input_pair(input, lane) * nvfp4_pair(weight, lane);
        weight += 9;
        input += 64;
    }
    float result = simd_sum(sum.x + sum.y);
    if (lane == 0) out[ulong(group.y) * n + column] = result;
}
