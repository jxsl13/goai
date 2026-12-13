#include <metal_stdlib>
using namespace metal;

struct RelativeAttention {
    uint heads, kvHeads, relativeDim, relativeRows;
    uint firstPos, capacity, window, chunks;
    float scale;
};

// A SIMD group reduces QK and the relative term together for its key range.
// Chunk zero accounts for the learned sink, which contributes mass and no V.
kernel void mha_relative128(device const float *queries [[buffer(0)]],
    device const float *relative [[buffer(1)]], device const half *keys [[buffer(2)]],
    device const half *values [[buffer(3)]], device const float *relativeKeys [[buffer(4)]],
    device const float *sinks [[buffer(5)]], device float *out [[buffer(6)]],
    constant RelativeAttention &p [[buffer(7)]], threadgroup float4 *partial [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort chunk [[simdgroup_index_in_threadgroup]]) {
    constexpr uint width = 128;
    constexpr uint vectors = width / 4;
    uint pos = p.firstPos + group.y;
    uint first = p.window == 0 ? 0 : pos + 1 - min(pos + 1, p.window);
    uint keysPerChunk = (pos + 1 - first + p.chunks - 1) / p.chunks;
    uint begin = first + chunk * keysPerChunk, end = min(begin + keysPerChunk, pos + 1);
    uint kvHead = group.x / (p.heads / p.kvHeads);
    ulong row = ulong(group.y) * p.heads + group.x;
    device const float4 *q = (device const float4 *)queries + row * vectors;
    float4 query = q[lane] * p.scale;
    float rel = lane < p.relativeDim ? relative[row * p.relativeDim + lane] : 0.0f;
    float peak = chunk == 0 ? sinks[row] : -INFINITY;
    float mass = chunk == 0 ? 1.0f : 0.0f;
    float4 sum = 0;
    uint physical = begin % p.capacity;
    for (uint key = begin; key < end; key++) {
        uint distance = pos - key;
        ulong index = (ulong(physical) * p.kvHeads + kvHead) * vectors + lane;
        float dotPart = dot(query, float4(((device const half4 *)keys)[index]));
        if (lane < p.relativeDim && distance < p.relativeRows)
            dotPart += rel * relativeKeys[ulong(distance) * p.relativeDim + lane];
        float score = simd_sum(dotPart);
        float next = max(peak, score);
        float keep = exp(peak - next), add = exp(score - next);
        mass = fma(keep, mass, add);
        sum = fma(float4(add), float4(((device const half4 *)values)[index]), keep * sum);
        peak = next;
        physical++;
        if (physical == p.capacity) physical = 0;
    }
    device float4 *dest = (device float4 *)out + row * vectors;
    if (p.chunks == 1) {
        dest[lane] = sum / mass;
        return;
    }
    threadgroup float4 *result = partial + uint(chunk) * (vectors + 1);
    result[lane] = sum;
    if (lane == 0) result[vectors] = float4(peak, mass, 0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (chunk != 0) return;
    // Chunk zero always contains the sink. Start from it so empty chunks
    // never produce an indeterminate -Inf - -Inf difference.
    float maxScore = peak;
    for (uint i = 1; i < p.chunks; i++)
        maxScore = max(maxScore, partial[i * (vectors + 1) + vectors].x);
    float totalMass = 0.0f;
    float4 total = 0;
    for (uint i = 0; i < p.chunks; i++) {
        threadgroup float4 *part = partial + i * (vectors + 1);
        float4 stat = part[vectors];
        float factor = exp(stat.x - maxScore);
        totalMass += factor * stat.y;
        total += factor * part[lane];
    }
    dest[lane] = total / totalMass;
}
