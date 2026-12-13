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

inline float situ_sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }

inline float situ_swiglu(float gate, float up, constant SiTUShape &p) {
    float activation = p.beta * tanh(gate / p.beta) * situ_sigmoid(gate);
    float linear = p.linearBeta * tanh(up / p.linearBeta);
    return activation * linear;
}


kernel void situ_route(device const float *logits [[buffer(0)]],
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
            prob = isnan(value) ? 0.0f : situ_sigmoid(value);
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
        out[ulong(slot) * p.hidden + column] = situ_swiglu(gValue, uValue, p);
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

// A Q5_K block stores 32-value affine groups. Each lane dequantizes eight
// consecutive elements, keeping its loads inside one scale group.
inline float4 situ_q5k_values(device const uchar *block, uint index) {
    uint group = index / 32;
    uint sub = index % 32;
    device const uchar *scales = block + 4;
    uint scale = group < 4 ? scales[group] & 63u : (scales[group+4] & 15u) | ((scales[group-4] >> 6) << 4);
    uint minimum = group < 4 ? scales[group+4] & 63u : (scales[group+4] >> 4) | ((scales[group] >> 6) << 4);
    float d = float(*(device const half *)block) * float(scale);
    float m = float(*(device const half *)(block+2)) * float(minimum);
    uint4 low = uint4(*(device const packed_uchar4 *)(block + 48 + (group/2)*32 + sub));
    uint4 high = uint4(*(device const packed_uchar4 *)(block + 16 + sub));
    uint4 q = ((low >> ((group & 1u)*4)) & 15u) | (((high >> group) & 1u) << 4);
    return fma(float4(q), float4(d), float4(-m));
}

kernel void q5k_situ_gate_up(device const float *x [[buffer(0)]],
    device const uchar *bank [[buffer(1)]], device const SiTUExpert *expert [[buffer(2)]],
    device const SiTURoute *routes [[buffer(3)]], device float *out [[buffer(4)]],
    constant SiTUShape &p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint column = 2 * group.x + simdgroup;
    if (column >= p.hidden) return;
    uint slot = group.y, id = routes[slot].expert, blocks = p.width / 256, index = lane * 8;
    ulong rowBytes = ulong(blocks) * 176;
    device const uchar *gate = bank + (ulong(id) * 2 * p.hidden + column) * rowBytes;
    device const uchar *up = gate + p.hidden * rowBytes;
    device const float *xrow = x + ulong(slot / p.topK) * p.width + index;
    float4 g = 0, u = 0;
    for (uint b = 0; b < blocks; b++) {
        float4 low = *(device const float4 *)xrow;
        float4 high = *(device const float4 *)(xrow + 4);
        g = fma(low, situ_q5k_values(gate, index), g);
        g = fma(high, situ_q5k_values(gate, index + 4), g);
        u = fma(low, situ_q5k_values(up, index), u);
        u = fma(high, situ_q5k_values(up, index + 4), u);
        gate += 176;
        up += 176;
        xrow += 256;
    }
    float expertScale = expert[id].gateUpScale;
    float gateValue = simd_sum(dot(g, float4(1))) * expertScale;
    float upValue = simd_sum(dot(u, float4(1))) * expertScale;
    if (lane == 0) {
        out[ulong(slot) * p.hidden + column] = situ_swiglu(gateValue, upValue, p);
    }
}

kernel void q8_situ_down(device const float *input [[buffer(0)]],
    device const uchar *bank [[buffer(1)]], device const SiTURoute *routes [[buffer(2)]],
    device float *out [[buffer(3)]], constant SiTUShape &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint column = 2 * group.x + simdgroup;
    if (column >= p.width) return;
    uint blocks = p.hidden / 32;
    ulong firstSlot = ulong(group.y) * p.topK;
    float total = 0;
    for (uint i = 0; i < p.topK; i++) {
        ulong slot = firstSlot + i;
        SiTURoute route = routes[slot];
        device const uchar *w = bank + (ulong(route.expert) * p.width + column) * blocks * 34;
        device const float *x = input + slot * p.hidden + lane;
        float sum = 0;
        for (uint b = 0; b < blocks; b++) {
            float scale = float(*(device const half *)w);
            sum = fma(*x, scale * float(as_type<char>(w[2+lane])), sum);
            w += 34;
            x += 32;
        }
        total = fma(sum, route.weight, total);
    }
    float result = simd_sum(total);
    if (lane == 0) out[ulong(group.y) * p.width + column] = result;
}
