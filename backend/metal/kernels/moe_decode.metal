#include <metal_stdlib>
using namespace metal;

struct Routing {
    uint experts, topK, raw;
    float scale;
    uint preload, biasMode;
};

constant bool indexedQ5 [[function_constant(0)]];

inline float4 indexed_legacy_values(device const uchar *w, uint chunk) {
    if (!indexedQ5) return float4(*(device const packed_char4 *)(w + 2 + chunk));

    // The fifth bits follow the scale as two little-endian 16-bit words.
    uint high = uint(*(device const ushort *)(w + 2)) |
                (uint(*(device const ushort *)(w + 4)) << 16);
    uchar4 packed = *(device const packed_uchar4 *)(w + 6 + chunk % 16);
    uint4 low = uint4(chunk < 16 ? packed & 15 : packed >> 4);
    uint4 extra = ((uint4(high) >> (chunk + uint4(0, 1, 2, 3))) & 1) << 4;
    return float4(low | extra) - 16.f;
}

// Each eight-lane team reads one 32-value block. A SIMD group shares its
// activation loads across two output channels of the selected expert.
kernel void qmatmul_legacy_indexed(
    device const float *input [[buffer(0)]], device const uchar *gate [[buffer(1)]],
    device const uchar *up [[buffer(2)]], device float *out [[buffer(3)]],
    device const uint *expert [[buffer(4)]], constant uint *shape [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 projectedUp;
    const uint k = shape[0], n = shape[1], topK = shape[2], slot = group.y;
    const bool paired = shape[3] != 0;
    const uint col = paired ? 2 * group.x : 4 * group.x + 2 * simd;
    const uint bytes = indexedQ5 ? 22 : 34;
    const uint blocks = k / 32, rowBytes = blocks * bytes;
    const uint chunk = (lane % 8) * 4;
    device const uchar *bank = paired && simd == 1 ? up : gate;
    device const uchar *weights = bank + (ulong(expert[slot]) * n + col) * rowBytes;
    device const float *x = input + ulong(paired ? slot / topK : slot) * k;
    float4 a = 0.0f, b = 0.0f;
    for (uint block = lane / 8; block < blocks; block += 4) {
        device const uchar *w = weights + block * bytes;
        const float4 value = *(device const float4 *)(x + block * 32 + chunk);
        const float scale = *(device const half *)w;
        const float nextScale = *(device const half *)(w + rowBytes);
        const float4 q = indexed_legacy_values(w, chunk);
        const float4 nextQ = indexed_legacy_values(w + rowBytes, chunk);
        a = fma(value, q * scale, a);
        b = fma(value, nextQ * nextScale, b);
    }
    float2 sum = float2(simd_sum(dot(a, float4(1.0f))), simd_sum(dot(b, float4(1.0f))));
    if (paired) {
        if (simd == 1 && lane == 0) projectedUp = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        if (lane == 0) sum = (sum / (1.0f + exp(-sum))) * projectedUp;
    }
    if (lane == 0) {
        out[ulong(slot) * n + col] = sum.x;
        out[ulong(slot) * n + col + 1] = sum.y;
    }
}

inline float4 indexed_q4_0_values(uchar4 packed, bool high) {
    return float4(high ? packed >> 4 : packed & 15) - 8.0f;
}

inline float2 indexed_q4_0_dot(device const float *x, device const uchar *weights,
                               uint blocks, uint n, uint col, ushort lane) {
    if (col >= n) return float2(0);
    uint feature = 4*(lane%4), rowBytes = blocks*18;
    device const uchar *w = weights + ulong(col)*rowBytes;
    float4 a = 0, b = 0;
    for (uint block = lane/4; block < blocks; block += 8) {
        device const uchar *first = w + 18*block;
        device const float4 *input = (device const float4 *)(x+32*block+feature);
        float4 low = input[0], high = input[4];
        uchar4 packed = *(device const packed_uchar4 *)(first+2+feature);
        float scale = float(*(device const half *)first);
        a = fma(low, scale*indexed_q4_0_values(packed, false), a);
        a = fma(high, scale*indexed_q4_0_values(packed, true), a);
        if (col+1 < n) {
            device const uchar *second = first+rowBytes;
            uchar4 other = *(device const packed_uchar4 *)(second+2+feature);
            float nextScale = float(*(device const half *)second);
            b = fma(low, nextScale*indexed_q4_0_values(other, false), b);
            b = fma(high, nextScale*indexed_q4_0_values(other, true), b);
        }
    }
    return float2(simd_sum(dot(a, float4(1))), simd_sum(dot(b, float4(1))));
}

kernel void qmatmul_q4_0_indexed(
    device const float *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device const uchar *up [[buffer(2)]], device float *out [[buffer(3)]],
    device const uint *expert [[buffer(4)]], constant uint *shape [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 projectedUp;
    constexpr uint down = 0, gateUp = 1, squaredUp = 2;
    uint k = shape[0], n = shape[1], topK = shape[2], pass = shape[3], slot = group.y;
    uint col = pass == gateUp ? 2*group.x : 4*group.x+2*simd;
    uint blocks = k/32;
    bool upPass = pass == gateUp && simd == 1;
    device const uchar *bank = (upPass ? up : weights) + ulong(expert[slot])*n*blocks*18;
    device const float *x = input + ulong(pass == down ? slot : slot/topK)*k;
    float2 sum = indexed_q4_0_dot(x, bank, blocks, n, col, lane);
    if (pass == gateUp) {
        if (upPass && lane == 0) projectedUp = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (upPass) return;
        if (lane == 0) sum = (sum/(1.0f+exp(-sum)))*projectedUp;
    } else if (pass == squaredUp) {
        sum = max(sum, 0.0f);
        sum *= sum;
    }
    if (lane == 0) {
        if (col < n) out[ulong(slot)*n+col] = sum.x;
        if (col+1 < n) out[ulong(slot)*n+col+1] = sum.y;
    }
}

constant ushort indexedMLX4Channels [[function_constant(1)]];

constant bool indexedShared [[function_constant(2)]];

// MLX4 experts use the CPU's 36-byte groups in place. The first
// word contains the BF16 parameters, followed by eight code words.
// Dense rows store all parameter pairs after the code words.
template<bool dense>
inline float4 indexed_mlx4_dot(device const float *x, device const uchar *weights,
                               uint blocks, uint n, uint col, ushort lane) {
    if (col >= n) return float4(0);
    const uint part = lane % 4;
    // Address rows only by adding offsets: subtracting an unsigned offset
    // from a device pointer wraps in 32 bits.
    device const uchar *rows = weights + ulong(col) * blocks * 36;
    const ulong stride = ulong(blocks) * 36;
    device const float4 *input = (device const float4 *)x + 4 * part;
    float4 sum = 0.0f;
    for (uint block = lane / 4; block < blocks; block += 8) {
        device const float4 *xi = input + 16 * block;
        const float4 x0 = xi[0], x1 = xi[1], x2 = xi[2], x3 = xi[3];
        const float4 even0 = float4(x0.xz, x1.xz), odd0 = float4(x0.yw, x1.yw);
        const float4 even1 = float4(x2.xz, x3.xz), odd1 = float4(x2.yw, x3.yw);
        // The odd codes stay in their high nibbles. Scale the corresponding
        // inputs once, then reuse them across output channels.
        const float factor = indexedMLX4Channels == 4 ? 0.0625f : 1.0f;
        const float4 hi0 = odd0 * factor, hi1 = odd1 * factor;
        const float inputs = dot((x0 + x1) + (x2 + x3), float4(1.0f));
        #pragma clang loop unroll(full)
        for (uint channel = 0; channel < indexedMLX4Channels; channel++) {
            device const uchar *r = rows + (col + channel < n ? channel * stride : 0);
            device const uint *words = (device const uint *)r;
            device const uint *group = words + (dense ? 8 * block : 9 * block + 1);
            const uint2 q = uint2(group[2 * part], group[1 + 2 * part]);
            const uchar4 q0 = as_type<uchar4>(q.x), q1 = as_type<uchar4>(q.y);
            const float dotq = dot(even0, float4(q0 & 15)) + dot(hi0, float4(indexedMLX4Channels == 4 ? (q0 & 240) : (q0 >> 4))) +
                               dot(even1, float4(q1 & 15)) + dot(hi1, float4(indexedMLX4Channels == 4 ? (q1 & 240) : (q1 >> 4)));
            const uint pair = words[dense ? 8 * blocks + block : 9 * block];
            const float2 params = float2(as_type<float>(pair << 16), as_type<float>(pair & 0xffff0000u));
            sum[channel] += params.x * dotq + params.y * inputs;
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < indexedMLX4Channels; c++) sum[c] = simd_sum(sum[c]);
    return sum;
}

kernel void qmatmul_mlx4_indexed(
    device const float *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device const uchar *up [[buffer(2)]], device float *out [[buffer(3)]],
    device const uint *expert [[buffer(4)]], constant uint *shape [[buffer(5)]],
    device const uchar *sharedW [[buffer(6), function_constant(indexedShared)]],
    device const uchar *sharedU [[buffer(7), function_constant(indexedShared)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 projectedUp;
    constexpr uint down = 0, gateUp = 1, squaredUp = 2;
    uint k = shape[0], n = shape[1], topK = shape[2], pass = shape[3], slot = group.y;
    // Gate and up share columns. Down uses both SIMD groups independently.
    uint col = indexedMLX4Channels * (pass == gateUp ? group.x : 2*group.x + simd);
    uint blocks = k/64;
    bool upPass = pass == gateUp && simd == 1;
    device const float *x = input + ulong(pass == down ? slot : (indexedShared ? 0 : slot/topK))*k;
    float4 sum;
    if (indexedShared && slot == topK) {
        // The extra slot has no route ID. Its weights use the dense row layout.
        sum = indexed_mlx4_dot<true>(x, upPass ? sharedU : sharedW, blocks, n, col, lane);
    } else {
        device const uchar *bank = (upPass ? up : weights) + ulong(expert[slot])*n*blocks*36;
        sum = indexed_mlx4_dot<false>(x, bank, blocks, n, col, lane);
    }
    if (pass == gateUp) {
        if (upPass && lane == 0) projectedUp = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (upPass) return;
        if (lane == 0) sum = (sum/(1.0f+exp(-sum)))*projectedUp;
    } else if (pass == squaredUp) {
        sum = max(sum, 0.0f);
        sum *= sum;
    }
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < indexedMLX4Channels; c++)
            if (col + c < n) out[ulong(slot)*n+col+c] = sum[c];
    }
}

inline float routing_score(float value) {
    uint magnitude = as_type<uint>(value) & 0x7fffffffu;
    return magnitude > 0x7f800000u ? -INFINITY : value;
}

inline float expert_affinity(float logit, uint mode, float peak, float invSum) {
    if (mode == 2) return 1.0f / (1.0f + exp(-logit));
    return (logit == peak ? 1.0f : exp(logit - peak)) * invSum;
}

// One SIMD group handles a token. Select by logit, breaking ties by expert
// index. Emit selected weights in expert order for the residual reduction.
kernel void route_experts(device const float *logits [[buffer(0)]],
                          device uint *experts [[buffer(1)]],
                          device float *weights [[buffer(2)]],
                          constant Routing &p [[buffer(3)]],
                          device const float *selectionBias [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    logits += ulong(row) * p.experts;
    experts += ulong(row) * p.topK;
    weights += ulong(row) * p.topK;
    float earlier = INFINITY;
    uint earlierID = 0;
    float peak = -INFINITY, total = 0.0f;
    float affinityPeak = -INFINITY, invSum = 1.0f;
    if (p.biasMode == 1) {
        float localMax = -INFINITY;
        for (uint i = lane; i < p.experts; i += 32) localMax = max(localMax, routing_score(logits[i]));
        affinityPeak = simd_max(localMax);
        float partial = 0.0f;
        for (uint i = lane; i < p.experts; i += 32) {
            partial += expert_affinity(routing_score(logits[i]), 1, affinityPeak, 1.0f);
        }
        invSum = 1.0f / simd_sum(partial);
    }

    bool parallelSort = p.topK <= 8;
    uint selectedID = UINT_MAX;
    float selectedWeight = 0.0f;
    // Keep two, four or eight scores per lane in registers and clear the
    // winning slot after each rank.
    bool useRegisters = p.preload != 0;
    bool wide = p.preload == 8;
    uint4 candidate = lane + uint4(0,32,64,96);
    uint4 candidateHigh = candidate + 128;
    float4 values = 0;
    float4 valuesHigh = 0;
    uint remaining = (1u << p.preload) - 1u;
    if (p.preload == 2) {
        values.xy = float2(routing_score(logits[lane]), routing_score(logits[lane + 32]));
    } else if (useRegisters) {
        values = float4(routing_score(logits[candidate[0]]), routing_score(logits[candidate[1]]),
                        routing_score(logits[candidate[2]]), routing_score(logits[candidate[3]]));
    }
    if (wide) {
        valuesHigh = float4(routing_score(logits[candidateHigh[0]]), routing_score(logits[candidateHigh[1]]),
                            routing_score(logits[candidateHigh[2]]), routing_score(logits[candidateHigh[3]]));
    }
    for (uint rank = 0; rank < p.topK; rank++) {
        float localBest = -INFINITY;
        uint localID = UINT_MAX;
        if (useRegisters) {
            bool4 valid = (remaining & uint4(1,2,4,8)) != 0;
            float4 scores = select(float4(-INFINITY), values, valid);
            localBest = max(max(scores[0], scores[1]), max(scores[2], scores[3]));
            uint4 ids = select(uint4(UINT_MAX), candidate, valid && scores == localBest);
            localID = min(min(ids[0], ids[1]), min(ids[2], ids[3]));
            if (wide) {
                bool4 highValid = (remaining & uint4(16,32,64,128)) != 0;
                float4 highScores = select(float4(-INFINITY), valuesHigh, highValid);
                float highBest = max(max(highScores[0], highScores[1]), max(highScores[2], highScores[3]));
                if (highBest > localBest || (highBest == localBest && localID == UINT_MAX)) {
                    uint4 highIDs = select(uint4(UINT_MAX), candidateHigh, highValid && highScores == highBest);
                    localID = min(min(highIDs[0], highIDs[1]), min(highIDs[2], highIDs[3]));
                    localBest = highBest;
                }
            }
        } else {
            for (uint i = lane; i < p.experts; i += 32) {
                float score = routing_score(logits[i]);
                if (p.biasMode) score = expert_affinity(score, p.biasMode, affinityPeak, invSum) + selectionBias[i];
                if (score > earlier || (score == earlier && i <= earlierID && rank != 0)) continue;
                if (score > localBest || (score == localBest && i < localID)) {
                    localBest = score;
                    localID = i;
                }
            }
        }
        float best = simd_max(localBest);
        uint id = simd_min(localBest == best ? localID : UINT_MAX);
        if (rank == 0) peak = best;
        float weight = p.biasMode ? expert_affinity(routing_score(logits[id]), p.biasMode, affinityPeak, invSum)
                                 : (best == peak ? 1.0f : exp(best - peak));
        total += weight;
        if (parallelSort) {
            if (lane == rank) {
                selectedID = id;
                selectedWeight = weight;
            }
        } else if (lane == 0) {
            experts[rank] = id;
            weights[rank] = weight;
        }
        if (useRegisters && (id & 31u) == lane) remaining &= ~(1u << (id / 32));
        earlier = best;
        earlierID = id;
    }
    if (p.raw == 1) {
        float partial = 0.0f;
        for (uint i = lane; i < p.experts; i += 32) {
            float score = routing_score(logits[i]);
            partial += score == peak ? 1.0f : exp(score - peak);
        }
        total = simd_sum(partial);
    }
    if (p.raw == 2) total = 1.0f;
    if (p.biasMode) total = max(total, 0x1p-14f);
    if (parallelSort) {
        // Lanes past topK hold UINT_MAX, so they cannot move a valid
        // expert when we count smaller IDs for the residual reduction.
        uint index = 0;
        #pragma clang loop unroll(full)
        for (ushort rank = 0; rank < 8; rank++) {
            index += simd_shuffle(selectedID, rank) < selectedID;
        }
        if (lane < p.topK) {
            experts[index] = selectedID;
            weights[index] = selectedWeight * (p.scale / total);
        }
        return;
    }
    if (lane == 0) {
        for (uint i = 0; i < p.topK; i++) weights[i] *= p.scale / total;
        for (uint i = 1; i < p.topK; i++) {
            uint id = experts[i], j = i;
            float weight = weights[i];
            for (; j > 0 && id < experts[j-1]; j--) {
                experts[j] = experts[j-1];
                weights[j] = weights[j-1];
            }
            experts[j] = id;
            weights[j] = weight;
        }
    }
}

kernel void accumulate_experts(device const float *outputs [[buffer(0)]],
                               device const float *weights [[buffer(1)]],
                               device float *residual [[buffer(2)]],
                               device const uint *mapping [[buffer(3)]],
                               constant uint *shape [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    uint width = shape[0], topK = shape[1];
    uint row = i / width, feature = i % width;
    ulong firstSlot = ulong(row) * topK;
    float value = residual[i];
    for (uint j = 0; j < topK; j++) {
        ulong slot = firstSlot + j;
        ulong routed = shape[2] ? mapping[slot] : slot;
        value += weights[slot] * outputs[routed * width + feature];
    }
    residual[i] = value;
}

struct ExpertTile {
    int expert, first, count;
};

struct ExpertGroups {
    atomic_uint rows;
    uint gateX;
    atomic_uint gateY;
    uint gateZ;
    uint downX;
    atomic_uint downY;
    uint downZ;
};

kernel void init_expert_groups(device ExpertGroups &groups [[buffer(0)]],
                               constant uint2 &gridWidths [[buffer(1)]]) {
    atomic_store_explicit(&groups.rows, 0, memory_order_relaxed);
    atomic_store_explicit(&groups.gateY, 0, memory_order_relaxed);
    atomic_store_explicit(&groups.downY, 0, memory_order_relaxed);
    groups.gateX = gridWidths.x;
    groups.downX = gridWidths.y;
    groups.gateZ = groups.downZ = 1;
}

struct ExpertGroupParams {
    uint slots, slotsPerInput, tileRows;
};

// Reserve one compact range per expert. The inverse mapping restores token
// and expert order even when GPU scheduling changes the order of those ranges.
kernel void group_experts(device const uint *routes [[buffer(0)]],
                          device uint *tokens [[buffer(1)]],
                          device uint *mapping [[buffer(2)]],
                          device ExpertTile *tiles [[buffer(3)]],
                          device ExpertGroups &groups [[buffer(4)]],
                          constant ExpertGroupParams &p [[buffer(5)]],
                          uint expert [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    // Contiguous lane ranges preserve slot order with a single prefix sum.
    // Four masks per lane cover a 512-token chunk with eight routes per token.
    constexpr uint cachedSlots = 4 * 32;
    uint perLane = (p.slots + 31) / 32;
    uint begin = lane * perLane;
    uint end = min(begin + perLane, p.slots);
    uint matches = 0;
    uint4 bits = 0;
    #pragma clang loop unroll_count(8)
    for (uint slot = begin; slot < end; ++slot) {
        uint j = slot - begin;
        bool hit = routes[slot] == expert;
        matches += hit;
        if (j < cachedSlots) bits[j / 32] |= uint(hit) << (j % 32);
    }
    uint count = simd_sum(matches);
    if (!count) return;
    uint tileCount = (count + p.tileRows - 1) / p.tileRows;
    uint first = 0, firstTile = 0;
    if (lane == 0) {
        first = atomic_fetch_add_explicit(&groups.rows, count, memory_order_relaxed);
        firstTile = atomic_fetch_add_explicit(&groups.gateY, tileCount, memory_order_relaxed);
        atomic_fetch_add_explicit(&groups.downY, tileCount, memory_order_relaxed);
    }
    first = simd_broadcast_first(first);
    firstTile = simd_broadcast_first(firstTile);
    for (uint i = lane; i < tileCount; i += 32) {
        tiles[firstTile + i] = ExpertTile{int(expert), int(first + p.tileRows*i), int(min(p.tileRows, count - p.tileRows*i))};
    }
    uint position = first + simd_prefix_exclusive_sum(matches);
    if (!matches) return;
    for (uint i = 0; i < 4; ++i) {
        uint mask = bits[i];
        while (mask) {
            uint slot = begin + 32 * i + ctz(mask);
            tokens[position] = slot / p.slotsPerInput;
            mapping[slot] = position++;
            mask &= mask - 1;
        }
    }
    // Larger batches only need to reread the uncached suffix.
    for (uint slot = begin + cachedSlots; slot < end; ++slot) {
        if (routes[slot] == expert) {
            tokens[position] = slot / p.slotsPerInput;
            mapping[slot] = position++;
        }
    }
}

// The M2 Pro single-column projection accumulates in input order.
// Preserve its rounding before broadcasting the gate to the residual row.
inline float shared_expert_factor(device const float4 *input, device const float4 *gate,
                                  threadgroup float4 *inputs, threadgroup float4 *weights, ushort tid) {
    constexpr uint vectors = 2048 / 4;
    for (uint j = tid; j < vectors; j += 256) {
        inputs[j] = input[j];
        weights[j] = gate[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        #pragma clang loop unroll_count(8)
        for (uint j = 0; j < vectors; j++) {
            float4 a = inputs[j], b = weights[j];
            sum = fma(a.x, b.x, sum);
            sum = fma(a.y, b.y, sum);
            sum = fma(a.z, b.z, sum);
            sum = fma(a.w, b.w, sum);
        }
        return 1.0f / (1.0f + exp(-sum));
    }
    return 0;
}

// Keep the 16 KiB staging area out of the projection threadgroups.
kernel void mlx4_shared_factor(device const float4 *input [[buffer(0)]],
    device const float4 *gate [[buffer(1)]], device float *factor [[buffer(2)]],
    ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 inputs[512], weights[512];
    float value = shared_expert_factor(input, gate, inputs, weights, tid);
    if (tid == 0) *factor = value;
}

kernel void add_shared_expert(device const float4 *input [[buffer(0)]],
    device const float4 *gate [[buffer(1)]], device const float4 *update [[buffer(2)]],
    device float4 *residual [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint vectors = 2048 / 4;
    threadgroup float weight;
    uint start = row * vectors;
    threadgroup float4 inputs[vectors], weights[vectors];
    float value = shared_expert_factor(input + start, gate, inputs, weights, tid);
    if (tid == 0) weight = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < vectors; j += 256) residual[start+j] += update[start+j] * weight;
}
