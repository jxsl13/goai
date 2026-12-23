#include <metal_stdlib>
using namespace metal;

struct DeltaShape {
    uint tokens;
    uint keyHeads;
    uint valueHeads;
    uint reset;
};

struct DeltaPreparation {
    uint keyHeads, valueHeads, taps, qkvStride;
};

constant bool independentRows [[function_constant(1)]];
constant bool promptSpans [[function_constant(2)]];

// Each SIMD group prepares one head. All token rows read the same
// immutable prefix, so speculative pairs can be prepared in parallel.
kernel void gated_delta_prepare128(
    device const float4 *qkv [[buffer(0)]], device const float *betaAlpha [[buffer(1)]],
    device const float4 *filters [[buffer(2)]], device float4 *history [[buffer(3)]],
    device const float *timeBias [[buffer(4)]], device const float *rate [[buffer(5)]],
    device float4 *q [[buffer(6)]], device float4 *k [[buffer(7)]], device float4 *v [[buffer(8)]],
    device float *decay [[buffer(9)]], device float *beta [[buffer(10)]],
    constant DeltaPreparation &shape [[buffer(11)]],
    constant uint2 *states [[buffer(12), function_constant(independentRows)]],
    constant uint4 *spans [[buffer(13), function_constant(promptSpans)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x;
    uint token = group.y, start = 0, slot = 0;
    bool reset = false;
    if (promptSpans) {
        uint4 span = spans[group.z];
        if (group.y >= span.y) return;
        start = span.x;
        token += start;
        slot = span.z;
        reset = span.w == 0;
    }
    const uint qkHeads = 2 * shape.keyHeads, dataHeads = qkHeads + shape.valueHeads;
    if (head == dataHeads) {
        const uint base = 2 * token * shape.valueHeads;
        for (uint h = lane; h < shape.valueHeads; h += 32) {
            const float alpha = betaAlpha[base + shape.valueHeads + h] + timeBias[h];
            const float tail = exp(-abs(alpha));
            // Retain small tails that would lose precision in log(1 + tail).
            const float logTail = tail < 0.0009765625f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail);
            const float softplus = max(alpha, 0.0f) + logTail;
            decay[token * shape.valueHeads + h] = exp(rate[h] * softplus);
            beta[token * shape.valueHeads + h] = 1.0f / (1.0f + exp(-betaAlpha[base + h]));
        }
        return;
    }

    const uint rowWidth = dataHeads * 32, part = head * 32 + lane;
    float4 value = 0.0f;
    if (independentRows) {
        uint2 state = states[token];
        uint historyBase = state.x * (shape.taps - 1) * rowWidth + part;
        float4 current = qkv[token * (shape.qkvStride / 4) + part];
        for (uint tap = 0; tap + 1 < shape.taps; ++tap) {
            float4 prior = state.y == 0 ? float4(0.f) : history[historyBase + tap * rowWidth];
            value = fma(prior, filters[tap * rowWidth + part], value);
            // Each lane owns its channel. Shift into the tap already consumed.
            if (tap > 0) history[historyBase + (tap - 1) * rowWidth] = prior;
        }
        value = fma(current, filters[(shape.taps - 1) * rowWidth + part], value);
        if (shape.taps > 1)
            history[historyBase + (shape.taps - 2) * rowWidth] = current;
    } else {
        for (uint tap = 0; tap < shape.taps; tap++) {
            const int row = int(group.y) + int(tap) + 1 - int(shape.taps);
            const float4 x = row >= 0 ? qkv[(start + uint(row)) * (shape.qkvStride / 4) + part]
                : reset ? float4(0.f) : history[(slot * (shape.taps - 1) + uint(row + int(shape.taps) - 1)) * rowWidth + part];
            value = fma(x, filters[tap * rowWidth + part], value);
        }
    }
    value /= 1.0f + exp(-value);
    if (head < qkHeads) {
        value *= rsqrt(simd_sum(dot(value, value)) + 1e-6f);
        if (head < shape.keyHeads) {
            q[(token * shape.keyHeads + head) * 32 + lane] = value * rsqrt(128.0f);
        } else {
            k[(token * shape.keyHeads + head - shape.keyHeads) * 32 + lane] = value;
        }
    } else {
        v[(token * shape.valueHeads + head - qkHeads) * 32 + lane] = value;
    }
}

// One lane owns four channels throughout the shift. Older history is
// consumed in increasing order, so short appends can update it in place.
kernel void gated_delta_history(device const float4 *qkv [[buffer(0)]],
                                device float4 *history [[buffer(1)]],
                                constant uint4 *spans [[buffer(2)]],
                                constant uint3 &shape [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint4 span = spans[gid.y];
    uint start = span.x, rows = span.y, slot = span.z, pos = span.w;
    uint keep = shape.x, width = shape.y, stride = shape.z;
    uint first = slot * keep * width + gid.x;
    for (uint i = 0; i < keep; ++i) {
        uint row = rows + i;
        float4 v = row >= keep ? qkv[(start + row - keep) * stride + gid.x]
                               : pos ? history[first + row * width] : float4(0.f);
        history[first + i * width] = v;
    }
}

constant bool saveFirstState [[function_constant(0)]];
// A verification pass reads the state and leaves it as it was.
constant bool keepState [[function_constant(3)]];

struct DeltaOutput {
    uint heads, gateStride, gateOffset;
    float epsilon;
};

// One SIMD group normalizes and gates a complete value head. Qwen4 gates
// with sigmoid(gate); Qwen3.5 gates with SiLU(gate) = gate * sigmoid(gate).
inline void gated_delta_output_head(device const float4 *input, device const float *gate,
                                    device const float4 *gain, device float4 *out,
                                    constant DeltaOutput &shape, uint2 group, ushort lane, bool silu) {
    const uint offset = (group.y * shape.heads + group.x) * 32 + lane;
    const uint gateIndex = group.y * shape.gateStride + shape.gateOffset + group.x * 128 + lane * 4;
    const float4 value = input[offset];
    const float rms = rsqrt(simd_sum(dot(value, value)) / 128.0f + shape.epsilon);
    const float4 logits = float4(*(device const packed_float4 *)(gate + gateIndex));
    float4 g = 1.0f / (1.0f + exp(-logits));
    if (silu) g *= logits;
    out[offset] = ((value * rms) * gain[lane]) * g;
}

kernel void gated_delta_output128(
    device const float4 *input [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float4 *gain [[buffer(2)]], device float4 *out [[buffer(3)]],
    constant DeltaOutput &shape [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    gated_delta_output_head(input, gate, gain, out, shape, group, lane, false);
}

kernel void gated_delta_output128_silu(
    device const float4 *input [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float4 *gain [[buffer(2)]], device float4 *out [[buffer(3)]],
    constant DeltaOutput &shape [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    gated_delta_output_head(input, gate, gain, out, shape, group, lane, true);
}

// Four SIMD lanes own one value row. Its 128 state coefficients stay in
// registers while the entire chunk advances, including for single-token decode.
kernel void gated_delta128(device const float4 *query [[buffer(0)]],
                           device const float4 *key [[buffer(1)]],
                           device const float *value [[buffer(2)]],
                           device const float *decay [[buffer(3)]],
                           device const float *beta [[buffer(4)]],
                           device const float4 *parent [[buffer(5)]],
                           device float *output [[buffer(6)]],
                           constant DeltaShape &shape [[buffer(7)]],
                           device float4 *next [[buffer(8)]],
                           device float4 *first [[buffer(9)]],
                           constant uint2 *states [[buffer(10), function_constant(independentRows)]],
                           constant uint4 *spans [[buffer(11), function_constant(promptSpans)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x / 4, lane = gid.x % 4;
    const uint head = row / 128, feature = row % 128;
    const uint keyHead = head % shape.keyHeads;
    // Each prompt owns a contiguous token range and a distinct state slot.
    uint slot = 0, firstToken = 0, endToken = shape.tokens;
    bool reset = shape.reset != 0;
    if (promptSpans) {
        uint4 span = spans[gid.y];
        firstToken = span.x;
        endToken = firstToken + span.y;
        slot = span.z;
        reset = span.w == 0;
    } else if (independentRows) {
        slot = states[gid.y].x;
        reset = states[gid.y].y == 0;
        firstToken = gid.y;
        endToken = firstToken + 1;
    }
    const uint baseRow = slot * (shape.valueHeads * 128) + row;
    float4 state[8];
    for (uint i = 0; i < 8; i++) {
        state[i] = reset ? float4(0.f) : parent[baseRow * 32 + lane + 4*i];
    }
    for (uint t = firstToken; t < endToken; t++) {
        const uint pos = t * shape.valueHeads + head;
        const uint base = (t * shape.keyHeads + keyHead) * 32 + lane;
        float4 prediction = 0, keys[8], queries[8];
        for (uint i = 0; i < 8; i++) {
            keys[i] = key[base + 4*i];
            queries[i] = query[base + 4*i];
            state[i] *= decay[pos];
            prediction = fma(state[i], keys[i], prediction);
        }
        float p = dot(prediction, float4(1));
        p += simd_shuffle_xor(p, 1);
        p += simd_shuffle_xor(p, 2);
        const float delta = (value[pos * 128 + feature] - p) * beta[pos];
        float4 projection = 0;
        for (uint i = 0; i < 8; i++) {
            state[i] = fma(keys[i], delta, state[i]);
            projection = fma(state[i], queries[i], projection);
        }
        float y = dot(projection, float4(1));
        y += simd_shuffle_xor(y, 1);
        y += simd_shuffle_xor(y, 2);
        if (lane == 0) output[pos * 128 + feature] = y;
        if (saveFirstState && t == 0) {
            for (uint i = 0; i < 8; i++) {
                first[row * 32 + lane + 4*i] = state[i];
            }
        }
    }
    if (keepState) return;
    for (uint i = 0; i < 8; i++) {
        next[baseRow * 32 + lane + 4*i] = state[i];
    }
}
