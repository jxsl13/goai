#include <metal_stdlib>
using namespace metal;

struct BF16ProjectionShape {
    uint rows, inputs, outputs;
};

constant ushort bf16Parts [[function_constant(0)]];

// Each lane widens the weights exactly and shares them across both inputs.
inline float2 bf16_dot_pair(device const float *x, device const ushort *w,
                            uint width, bool paired, uint start, uint step) {
    float4 first = 0.0f, second = 0.0f;
    const uint vectors = width / 4;
    for (uint j = start; j < vectors; j += step) {
        const uint i = 4 * j;
        const ushort4 raw = *(device const packed_ushort4 *)(w + i);
        const float4 value = as_type<float4>(uint4(raw) << 16);
        first = fma(float4(*(device const packed_float4 *)(x + i)), value, first);
        if (paired) {
            second = fma(float4(*(device const packed_float4 *)(x + width + i)), value, second);
        }
    }
    if (start == 0) {
        for (uint i = 4 * vectors; i < width; i++) {
            const float value = as_type<float>(uint(w[i]) << 16);
            first.x = fma(x[i], value, first.x);
            if (paired) second.x = fma(x[width + i], value, second.x);
        }
    }
    return float2(simd_sum(dot(first, float4(1.0f))), simd_sum(dot(second, float4(1.0f))));
}

kernel void bf16_projection(device const float *input [[buffer(0)]],
    device const ushort *weights [[buffer(1)]], device float *output [[buffer(2)]],
    constant BF16ProjectionShape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = bf16Parts == 1 ? 2 * group.x + simd : group.x;
    const uint row = 2 * group.y;
    if (col >= s.outputs) return;
    const bool paired = row + 1 < s.rows;
    device const float *x = input + ulong(row) * s.inputs;
    device const ushort *w = weights + ulong(col) * s.inputs;
    const uint start = bf16Parts == 1 ? lane : 32 * simd + lane;
    float2 sum = bf16_dot_pair(x, w, s.inputs, paired, start, 32 * bf16Parts);
    if (bf16Parts > 1) {
        // Split the inner dimension when the number of output channels alone
        // provides too few groups to keep the device busy.
        threadgroup float2 partials[4];
        if (lane == 0) partials[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (ushort part = 1; part < bf16Parts; part++) sum += partials[part];
        }
    }
    if (lane == 0) {
        output[ulong(row) * s.outputs + col] = sum.x;
        if (paired) output[ulong(row + 1) * s.outputs + col] = sum.y;
    }
}
