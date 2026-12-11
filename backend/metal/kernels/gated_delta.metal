#include <metal_stdlib>
using namespace metal;

struct DeltaShape {
    uint tokens;
    uint keyHeads;
    uint valueHeads;
};

constant bool saveFirstState [[function_constant(0)]];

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
                           uint tid [[thread_position_in_grid]]) {
    const uint row = tid / 4, lane = tid % 4;
    const uint head = row / 128, feature = row % 128;
    const uint keyHead = head % shape.keyHeads;
    float4 state[8];
    for (uint i = 0; i < 8; i++) {
        state[i] = parent[row * 32 + lane + 4*i];
    }
    for (uint t = 0; t < shape.tokens; t++) {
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
    for (uint i = 0; i < 8; i++) {
        next[row * 32 + lane + 4*i] = state[i];
    }
}
