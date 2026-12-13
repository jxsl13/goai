#include <metal_stdlib>
using namespace metal;

struct InklingStage {
    uint width, count, rows, position, heads;
    float clip, epsilon, scale;
};

// Bank vectors were normalized when written. Normalize the live residual,
// score each depth with the query, and mix the normalized vectors.
kernel void inkling_depth_mix(device const float *current [[buffer(0)]],
    device const float *bank [[buffer(1)]], device const float *queries [[buffer(2)]],
    device float *out [[buffer(3)]], constant InklingStage &p [[buffer(5)]],
    threadgroup float *weights [[threadgroup(0)]], uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    device const float *query = queries + ulong(row) * p.width;
    float squared = 0.0f, cross = 0.0f;
    for (uint j = lane; j < p.width; j += 32) {
        float value = current[j];
        squared = fma(value, value, squared);
        cross = fma(value, query[j], cross);
    }
    float unit = rsqrt(simd_sum(squared) / p.width + p.epsilon);
    float scale = rsqrt(float(p.width));
    float currentScore = simd_sum(cross) * unit * scale;
    float peak = currentScore;
    for (uint block = 0; block < p.count; block++) {
        float partial = 0.0f;
        device const float *previous = bank + ulong(block) * p.width;
        for (uint j = lane; j < p.width; j += 32)
            partial = fma(previous[j], query[j], partial);
        float score = simd_sum(partial) * scale;
        peak = max(peak, score);
        if (lane == 0) weights[block] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float currentWeight = exp(currentScore - peak);
    if (lane == 0) {
        float total = currentWeight;
        for (uint block = 0; block < p.count; block++) {
            float w = exp(weights[block] - peak);
            weights[block] = w;
            total += w;
        }
        weights[p.count] = 1.0f / total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out += ulong(row) * p.width;
    for (uint j = lane; j < p.width; j += 32) {
        float sum = currentWeight * unit * current[j];
        for (uint block = 0; block < p.count; block++)
            sum = fma(weights[block], bank[ulong(block) * p.width + j], sum);
        out[j] = sum * weights[p.count];
    }
}

// Q, K and R use per-head L2 clipping. V uses RMS normalization. Only Q
// and R have per-feature gains, and the post-scale carries the position term.
kernel void inkling_head_transform(device float *values [[buffer(0)]],
    device const float *gain [[buffer(1)]], constant InklingStage &p [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    ulong start = ulong(head) * p.width;
    float squared = 0.0f;
    for (uint j = lane; j < p.width; j += 32) {
        float value = values[start + j] * (p.count ? gain[start + j] : 1.0f);
        squared = fma(value, value, squared);
        values[start + j] = value;
    }
    float norm = simd_sum(squared);
    float factor = p.clip > 0.0f ? (norm > p.clip*p.clip ? p.clip * rsqrt(norm) : 1.0f)
                                : rsqrt(norm / p.width + p.epsilon);
    factor *= p.scale;
    for (uint j = lane; j < p.width; j += 32) values[start + j] *= factor;
}

// The static weights are ordered from oldest to newest. Dynamic per-head
// weights start at lag zero. History retains the unfiltered input rows.
kernel void inkling_convolution(device const float *input [[buffer(0)]],
    device const float *filters [[buffer(1)]], device const float *dynamic [[buffer(2)]],
    device float *history [[buffer(3)]], device float *out [[buffer(4)]],
    constant InklingStage &p [[buffer(5)]], uint feature [[thread_position_in_grid]]) {
    if (feature >= p.width) return;
    uint taps = p.count, previous = taps - 1;
    device const float *weight = filters + ulong(feature) * taps;
    float raw = input[feature];
    float sum = weight[previous] * raw;
    uint lagCount = min(p.position, previous);
    for (uint lag = lagCount; lag > 0; lag--) {
        uint slot = (p.position - lag) % previous;
        sum += weight[previous - lag] * history[ulong(slot) * p.width + feature];
    }
    if (p.heads) {
        uint head = feature / (p.width / p.heads);
        device const float *delta = dynamic + ulong(head) * taps;
        sum += delta[0] * raw;
        for (uint lag = 1; lag <= lagCount; lag++) {
            uint slot = (p.position - lag) % previous;
            sum += delta[lag] * history[ulong(slot) * p.width + feature];
        }
    }
    history[ulong(p.position % previous) * p.width + feature] = raw;
    out[feature] = (sum + raw) * p.scale;
}

kernel void inkling_control(device float *current [[buffer(0)]],
    device const float *message [[buffer(1)]], device const float *gain [[buffer(2)]],
    device const float *forget [[buffer(3)]], constant InklingStage &p [[buffer(5)]],
    uint feature [[thread_position_in_grid]]) {
    if (feature < p.width) {
        float previous = current[feature];
        current[feature] = (previous - tanh(forget[feature]) * previous)
                         + tanh(gain[feature]) * message[feature];
    }
}

kernel void inkling_logit_cap(device float *logits [[buffer(0)]],
    constant InklingStage &p [[buffer(5)]], uint feature [[thread_position_in_grid]]) {
    if (feature < p.width) logits[feature] = p.clip * tanh(logits[feature] / p.clip);
}
