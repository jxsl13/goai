#include <metal_stdlib>
using namespace metal;

struct DenseProjectionShape {
    uint rows, inputs, outputs;
};

constant ushort projectionParts [[function_constant(0)]];
constant ushort weightType [[function_constant(1)]];

inline float4 load_dense4(device const ushort *w) {
    return as_type<float4>(uint4(*(device const packed_ushort4 *)w) << 16);
}
inline float4 load_dense4(device const half *w) {
    return float4(*(device const packed_half4 *)w);
}
inline float4 load_dense4(device const float *w) {
    return float4(*(device const packed_float4 *)w);
}
inline float load_dense(device const ushort *w) { return as_type<float>(uint(*w) << 16); }
inline float load_dense(device const half *w) { return float(*w); }
inline float load_dense(device const float *w) { return *w; }

// Each lane widens the weights exactly and shares them across both inputs.
template <typename T>
inline float2 dense_dot_pair(device const float *x, device const T *w,
                            uint width, bool paired, uint start, uint step) {
    float4 first = 0.0f, second = 0.0f;
    const uint vectors = width / 4;
    for (uint j = start; j < vectors; j += step) {
        const uint i = 4 * j;
        const float4 value = load_dense4(w + i);
        first = fma(float4(*(device const packed_float4 *)(x + i)), value, first);
        if (paired) {
            second = fma(float4(*(device const packed_float4 *)(x + width + i)), value, second);
        }
    }
    if (start == 0) {
        for (uint i = 4 * vectors; i < width; i++) {
            const float value = load_dense(w + i);
            first.x = fma(x[i], value, first.x);
            if (paired) second.x = fma(x[width + i], value, second.x);
        }
    }
    return float2(simd_sum(dot(first, float4(1.0f))), simd_sum(dot(second, float4(1.0f))));
}

kernel void dense_projection(device const float *input [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *output [[buffer(2)]],
    constant DenseProjectionShape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = projectionParts == 1 ? 2 * group.x + simd : group.x;
    const uint row = 2 * group.y;
    if (col >= s.outputs) return;
    const bool paired = row + 1 < s.rows;
    device const float *x = input + ulong(row) * s.inputs;
    const ulong base = ulong(col) * s.inputs;
    const uint start = projectionParts == 1 ? lane : 32 * simd + lane;
    float2 sum;
    if (weightType == 0) sum = dense_dot_pair(x, (device const float *)weights + base, s.inputs, paired, start, 32 * projectionParts);
    else if (weightType == 1) sum = dense_dot_pair(x, (device const half *)weights + base, s.inputs, paired, start, 32 * projectionParts);
    else sum = dense_dot_pair(x, (device const ushort *)weights + base, s.inputs, paired, start, 32 * projectionParts);
    if (projectionParts > 1) {
        // Split the inner dimension when the number of output channels alone
        // provides too few groups to keep the device busy.
        threadgroup float2 partials[4];
        if (lane == 0) partials[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        if (lane == 0) {
            #pragma clang loop unroll(full)
            for (ushort part = 1; part < projectionParts; part++) sum += partials[part];
        }
    }
    if (lane == 0) {
        output[ulong(row) * s.outputs + col] = sum.x;
        if (paired) output[ulong(row + 1) * s.outputs + col] = sum.y;
    }
}

// Widen each BF16 bit pattern before the FP32 matrix product.
kernel void expand_bf16_projection(device const ushort *weights [[buffer(0)]],
    device float4 *expanded [[buffer(1)]], uint index [[thread_position_in_grid]]) {
    expanded[index] = load_dense4(weights + 4 * index);
}

// Pair consecutive inputs to share F32 weight loads. A SIMD group with no
// active row skips the dot product and still clears both destinations.
kernel void masked_f32_projection(device const float *input [[buffer(0)]],
    device const float *weights [[buffer(1)]], device float *out [[buffer(2)]],
    device const float *mask [[buffer(3)]], constant DenseProjectionShape &s [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = 2 * group.x + simd;
    if (col >= s.outputs) return;
    const uint row = 2 * group.y;
    const bool paired = row + 1 < s.rows;
    const uint pos = row * s.outputs + col;
    const float firstScale = mask[pos];
    const float secondScale = paired ? mask[pos + s.outputs] : 0.0f;
    const bool first = firstScale != 0.0f;
    const bool second = secondScale != 0.0f;
    float2 sum = 0.0f;
    if (first || second) {
        const device float *x = input + ulong(row + !first) * s.inputs;
        const device float *w = weights + ulong(col) * s.inputs;
        sum = dense_dot_pair(x, w, s.inputs, first && second, lane, 32);
        if (!first) sum = float2(0.0f, sum.x);
    }
    if (lane == 0) {
        out[pos] = sum.x * firstScale;
        if (paired) out[pos + s.outputs] = sum.y * secondScale;
    }
}
