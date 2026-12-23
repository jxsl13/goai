#include <metal_stdlib>
using namespace metal;

// A thread owns up to four values across both reductions. The barrier
// before reusing partials protects readers of the first reduction.
kernel void sandwich_norm(device float *residual [[buffer(0)]], device const float *update [[buffer(1)]],
    device const float *post [[buffer(2)]], device const float *pre [[buffer(3)]], device float *out [[buffer(4)]],
    constant uint &dim [[buffer(5)]], constant float &eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float partials[8];
    uint base = row * dim + lane;
    float values[4];
    float sum = 0;
    for (uint j = 0; j < dim; j += 256) {
        float v = update[base + j];
        values[j / 256] = v;
        sum += v * v;
    }
    sum = simd_sum(sum);
    if ((lane & 31) == 0) partials[lane / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint i = 0; i < 8; i++) sum += partials[i];
    float inv = rsqrt(sum / float(dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint j = 0; j < dim; j += 256) {
        float v = residual[base + j] + values[j / 256] * inv * post[lane + j];
        residual[base + j] = values[j / 256] = v;
        sum += v * v;
    }
    sum = simd_sum(sum);
    if ((lane & 31) == 0) partials[lane / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint i = 0; i < 8; i++) sum += partials[i];
    inv = rsqrt(sum / float(dim) + eps);
    for (uint j = 0; j < dim; j += 256) out[base + j] = values[j / 256] * inv * pre[lane + j];
}

// Each lane owns both components of one rotary pair. Keep the two
// halves separate during reduction to match the split RMSNorm order.
kernel void head_norm_rope(device float *queries [[buffer(0)]], device float *keys [[buffer(1)]],
    device const float *qGain [[buffer(2)]], device const float *kGain [[buffer(3)]],
    device const float *inv [[buffer(4)]], constant uint2 &heads [[buffer(5)]],
    constant float &eps [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) {
    uint width = size.x;
    bool key = group.x >= heads.x;
    uint head = key ? group.x - heads.x : group.x;
    uint base = (group.y * (key ? heads.y : heads.x) + head) * (2 * width) + lane;
    device float *data = key ? keys : queries;
    device const float *gain = key ? kGain : qGain;
    float a = data[base], b = data[base + width];
    threadgroup float partials[8];
    float lo = simd_sum(a * a), hi = simd_sum(b * b);
    if ((lane & 31) == 0) {
        partials[lane / 32] = lo;
        partials[(lane + width) / 32] = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < width / 16; ++i) sum += partials[i];
    float scale = rsqrt(sum / float(2 * width) + eps);
    a *= scale;
    b *= scale;
    a *= gain[lane];
    b *= gain[lane + width];
    float angle = inv[lane] * float(group.y);
    float c = cos(angle), s = sin(angle);
    data[base] = a * c - b * s;
    data[base + width] = b * c + a * s;
}
