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

struct SiTUExpert {
    float bias, gateUpScale, downScale;
};

struct SiTURoute {
    uint expert;
    float weight;
};

struct SiTUShape {
    uint width, hidden, experts, topK;
    float scale, beta, linearBeta;
};

inline float nvfp4_sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }

kernel void nvfp4_situ_route(device const float *logits [[buffer(0)]],
    device const SiTUExpert *expert [[buffer(1)]], device SiTURoute *routes [[buffer(2)]],
    constant SiTUShape &p [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    logits += ulong(row) * p.experts;
    routes += ulong(row) * p.topK;
    float scores[8], probabilities[8];
    uint remaining = 0;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 8; j++) {
        uint id = j * 32 + lane;
        float score = -INFINITY, prob = 0.0f;
        if (id < p.experts) {
            float value = logits[id];
            prob = isnan(value) ? 0.0f : nvfp4_sigmoid(value);
            // The score bias chooses experts. It does not change mixing weights.
            score = prob + expert[id].bias;
            remaining |= 1u << j;
        }
        scores[j] = score;
        probabilities[j] = prob;
    }
    float total = 0.0f;
    for (uint rank = 0; rank < p.topK; rank++) {
        float best = -INFINITY;
        uint bestID = UINT_MAX;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 8; j++) {
            uint id = j * 32 + lane;
            if ((remaining & (1u << j)) && (scores[j] > best || (scores[j] == best && id < bestID))) {
                best = scores[j];
                bestID = id;
            }
        }
        float peak = simd_max(best);
        uint id = simd_min(best == peak ? bestID : UINT_MAX);
        ushort winner = id % 32;
        ushort index = id / 32;
        float prob = simd_shuffle(probabilities[index], winner);
        if (lane == winner) remaining &= ~(1u << index);
        if (lane == 0) {
            routes[rank] = SiTURoute{id, prob};
            total += prob;
        }
    }
    if (lane == 0) {
        float factor = p.scale / (total + 1e-20f);
        for (uint i = 0; i < p.topK; i++)
            routes[i].weight *= factor * expert[routes[i].expert].downScale;
    }
}

kernel void nvfp4_situ_gate_up(device const float *x [[buffer(0)]],
    device const uint *bank [[buffer(1)]], device const SiTUExpert *expert [[buffer(2)]],
    device const SiTURoute *routes [[buffer(3)]], device float *out [[buffer(4)]],
    constant SiTUShape &p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint column = 2 * group.x + simdgroup;
    if (column >= p.hidden) return;
    uint slot = group.y, id = routes[slot].expert, blocks = p.width / 64;
    ulong rowWords = ulong(blocks) * 9;
    device const uint *gate = bank + (ulong(id) * 2 * p.hidden + column) * rowWords;
    device const uint *up = gate + p.hidden * rowWords;
    device const float *xrow = x + ulong(slot / p.topK) * p.width;
    float2 g = 0, u = 0;
    for (uint b = 0; b < blocks; b++) {
        float2 values = nvfp4_input_pair(xrow, lane);
        g += values * nvfp4_pair(gate, lane);
        u += values * nvfp4_pair(up, lane);
        gate += 9;
        up += 9;
        xrow += 64;
    }
    float scale = expert[id].gateUpScale;
    float gValue = simd_sum(g.x + g.y) * scale;
    float uValue = simd_sum(u.x + u.y) * scale;
    if (lane == 0) {
        float activation = p.beta * tanh(gValue / p.beta) * nvfp4_sigmoid(gValue);
        float linear = p.linearBeta * tanh(uValue / p.linearBeta);
        out[ulong(slot) * p.hidden + column] = activation * linear;
    }
}

kernel void nvfp4_situ_down(device const float *input [[buffer(0)]],
    device const uint *bank [[buffer(1)]], device const SiTURoute *routes [[buffer(2)]],
    device float *out [[buffer(3)]], constant SiTUShape &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint column = 2 * group.x + simdgroup;
    if (column >= p.width) return;
    uint blocks = p.hidden / 64;
    ulong firstSlot = ulong(group.y) * p.topK;
    float2 total = 0;
    for (uint i = 0; i < p.topK; i++) {
        ulong slot = firstSlot + i;
        SiTURoute route = routes[slot];
        device const uint *w = bank + (ulong(route.expert) * p.width + column) * blocks * 9;
        device const float *x = input + slot * p.hidden;
        float2 sum = 0;
        for (uint b = 0; b < blocks; b++) {
            sum += nvfp4_input_pair(x, lane) * nvfp4_pair(w, lane);
            w += 9;
            x += 64;
        }
        total += sum * route.weight;
    }
    float result = simd_sum(total.x + total.y);
    if (lane == 0) out[ulong(group.y) * p.width + column] = result;
}
