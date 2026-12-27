#include <metal_stdlib>
using namespace metal;

// DeepSeek-V4 shares one 512-channel key/value vector across all heads.
// The row table names the visible window and selected compressed keys.
// One threadgroup owns a (prompt row, head) pair.
kernel void shared_kv_512(device const float4 *q [[buffer(0)]],
                          device const float4 *kv [[buffer(1)]],
                          device const uint *rows [[buffer(2)]],
                          device const float *sinks [[buffer(3)]],
                          device float4 *out [[buffer(4)]],
                          constant uint2 &shape [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[1024];
    const uint offset = (group.y * shape.x + group.x) * 128;
    q += offset;
    rows += group.y * shape.y;
    uint count = rows[0];
    rows++;
    float4 a = q[lane], b = q[32 + lane], c = q[64 + lane], d = q[96 + lane];
    for (uint i = simd; i < count; i += 4) {
        device const float4 *k = kv + rows[i] * 128 + lane;
        float value = dot(a,k[0]) + dot(b,k[32]) + dot(c,k[64]) + dot(d,k[96]);
        float score = simd_sum(value) * rsqrt(512.0f);
        if (!lane) scores[i] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd) {
        float sink = sinks[group.x];
        float peak = sink;
        for (uint i = lane; i < count; i += 32) peak = max(peak, scores[i]);
        peak = simd_max(peak);
        float sum = 0;
        for (uint i = lane; i < count; i += 32) {
            float p = exp(scores[i] - peak);
            scores[i] = p;
            sum += p;
        }
        float inv = 1.0f / (simd_sum(sum) + exp(sink - peak));
        for (uint i = lane; i < count; i += 32) scores[i] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 result = 0;
    for (uint i = 0; i < count; i++) result += kv[rows[i] * 128 + tid] * scores[i];
    out[offset + tid] = result;
}
