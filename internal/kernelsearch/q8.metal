#include <metal_stdlib>
using namespace metal;

constant ushort rowsPerSimd [[function_constant(0)]];
constant ushort simdgroups [[function_constant(1)]];
constant ushort lanesPerBlock [[function_constant(2)]]; // 4 or 8
constant uint fixedBlocks [[function_constant(3)]];     // 0 reads the count at run time
constant bool halfValues [[function_constant(4)]];
constant ushort skipped [[function_constant(5)]];       // blocks left out, to test the check

kernel void q8_row(device const float4 *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                   device float *out [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
                   uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                   ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint blocks = fixedBlocks ? fixedBlocks : shape.x / 32;
    ushort lanes = 32 / rowsPerSimd, l = lane % lanes;
    uint row = (group * simdgroups + simd) * rowsPerSimd + lane / lanes;
    bool live = row < shape.y;
    device const uchar *weights = w + size_t(live ? row : 0) * blocks * 34;
    ushort chunk = l % lanesPerBlock;
    float sum = 0;
    for (uint b = l / lanesPerBlock; b < blocks - skipped; b += lanes / lanesPerBlock) {
        device const uchar *block = weights + b * 34;
        float scale = float(*reinterpret_cast<device const half *>(block));
        device const char2 *q = reinterpret_cast<device const char2 *>(block + 2 + 32 / lanesPerBlock * chunk);
        device const float4 *in = x + b * 8 + 8 / lanesPerBlock * chunk;
        if (halfValues) sum += float(dot(half4(in[0]), half4(half2(q[0]), half2(q[1])))) * scale;
        else sum += dot(in[0], float4(float2(q[0]), float2(q[1]))) * scale;
        if (lanesPerBlock == 4) sum += dot(in[1], float4(float2(q[2]), float2(q[3]))) * scale;
    }
    if (rowsPerSimd == 1) sum = simd_sum(sum);
    else for (ushort d = lanes / 2; d > 0; d /= 2) sum += simd_shuffle_xor(sum, d);
    if (l == 0 && live) out[row] = sum;
}

// One lane per weight of a block, the form of goai before the search.
kernel void q8_row_lanes(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                         device float *out [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint blocks = shape.x / 32, row = group * 2 + simd;
    if (row >= shape.y) return;
    float sum = 0;
    for (uint b = 0; b < blocks; b++) {
        device const uchar *block = w + (row * blocks + b) * 34;
        ushort scale = ushort(block[0]) | ushort(block[1]) << 8;
        sum += x[b * 32 + lane] * float(as_type<half>(scale)) * float(char(block[2 + lane]));
    }
    sum = simd_sum(sum);
    if (lane == 0) out[row] = sum;
}
