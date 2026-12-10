#include <metal_stdlib>
using namespace metal;

struct KVAppend {
    uint kOffset, kStride, vOffset, vStride;
    uint destination, destinationStride, rows, width, values;
};

// The byte plane has a contiguous 64-byte head row. The half plane stores
// one scale for each group of 32 values.
kernel void pack_q8_kv(device const float *keys [[buffer(0)]],
                       device const float *values [[buffer(1)]],
                       device char *keysQ8 [[buffer(2)]],
                       device char *valuesQ8 [[buffer(3)]],
                       constant KVAppend &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint block = 4 * group.x + simd;
    uint feature = block * 32;
    if (feature >= p.width) return;
    uint row = group.y;
    float k = keys[p.kOffset + row * p.kStride + feature + lane];
    float v = values[p.vOffset + row * p.vStride + feature + lane];
    float2 peak = float2(simd_max(abs(k)), simd_max(abs(v)));
    half2 steps = half2(peak / 127.0f);
    uint index = p.destination + row * p.destinationStride + feature;
    if (lane == 0) {
        ((device half *)(keysQ8 + p.values))[index / 32] = steps.x;
        ((device half *)(valuesQ8 + p.values))[index / 32] = steps.y;
    }
    float2 reciprocal = select(float2(0), float2(127) / peak, steps != half2(0));
    float2 rounded = clamp(rint(float2(k, v) * reciprocal), -127.0f, 127.0f);
    keysQ8[index + lane] = char(rounded.x);
    valuesQ8[index + lane] = char(rounded.y);
}

struct KVAttention {
    uint queries, keys, heads, kvHeads, chunks, values;
    float scale;
};

struct PartialAttention {
    float maximum, mass;
    float2 sum[32];
};

inline float4 q8_values(uint packed) {
    return float4(as_type<char4>(packed));
}

// One threadgroup owns a query head. A SIMD group processes eight cached
// positions at a time, using four lanes for each 64-wide K/V vector.
kernel void mha_q8_kv(device const float *q [[buffer(0)]],
                      device const char *k [[buffer(1)]],
                      device const char *v [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      constant KVAttention &p [[buffer(4)]],
                      threadgroup PartialAttention *partial [[threadgroup(0)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]],
                      ushort chunk [[simdgroup_index_in_threadgroup]]) {
    uint keyLimit = p.keys - p.queries + group.y + 1;
    uint kvHead = group.x / (p.heads / p.kvHeads);
    uint per = (p.keys + p.chunks - 1) / p.chunks;
    uint start = chunk * per;
    uint end = min(start + per, keyLimit);
    uint part = lane % 4;
    uint scaleIndex = part / 2;
    uint qRow = (group.y * p.heads + group.x) * 64;
    device const float4 *query = (device const float4 *)(q + qRow + part * 16);
    float4 q0 = query[0], q1 = query[1], q2 = query[2], q3 = query[3];
    device const half2 *ks = (device const half2 *)(k + p.values);
    device const half2 *vs = (device const half2 *)(v + p.values);

    float m = -INFINITY, mass = 0.0f;
    float4 sums[4] = {};
    for (uint key = start + lane / 4; key < end; key += 8) {
        uint row = key * p.kvHeads + kvHead;
        uint4 kw = ((device const uint4 *)k)[4 * row + part];
        uint4 vw = ((device const uint4 *)v)[4 * row + part];
        float score = dot(q0, q8_values(kw.x)) + dot(q1, q8_values(kw.y)) +
                      dot(q2, q8_values(kw.z)) + dot(q3, q8_values(kw.w));
        score *= float(ks[row][scaleIndex]);
        score += simd_shuffle_xor(score, 1);
        score += simd_shuffle_xor(score, 2);
        score *= p.scale;

        float maximum = max(m, score);
        float previousWeight = exp(m - maximum), weight = exp(score - maximum);
        mass = previousWeight * mass + weight;
        float scaledWeight = weight * float(vs[row][scaleIndex]);
        sums[0] = previousWeight * sums[0] + scaledWeight * q8_values(vw.x);
        sums[1] = previousWeight * sums[1] + scaledWeight * q8_values(vw.y);
        sums[2] = previousWeight * sums[2] + scaledWeight * q8_values(vw.z);
        sums[3] = previousWeight * sums[3] + scaledWeight * q8_values(vw.w);
        m = maximum;
    }
    for (ushort offset = 4; offset < 32; offset <<= 1) {
        float previous = simd_shuffle_xor(m, offset), weight = simd_shuffle_xor(mass, offset);
        float maximum = max(m, previous);
        float a = maximum == -INFINITY ? 0.0f : exp(m - maximum);
        float b = maximum == -INFINITY ? 0.0f : exp(previous - maximum);
        mass = a * mass + b * weight;
        for (ushort i = 0; i < 4; i++) sums[i] = a * sums[i] + b * simd_shuffle_xor(sums[i], offset);
        m = maximum;
    }
    if (lane < 4) {
        if (lane == 0) {
            partial[chunk].maximum = m;
            partial[chunk].mass = mass;
        }
        for (ushort i = 0; i < 4; i++) {
            partial[chunk].sum[8 * lane + 2 * i] = sums[i].xy;
            partial[chunk].sum[8 * lane + 2 * i + 1] = sums[i].zw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (chunk != 0) return;

    m = -INFINITY;
    mass = 0.0f;
    float2 sum = 0.0f;
    for (uint c = 0; c < p.chunks; c++) {
        float a = 0.0f, b = 0.0f;
        uint valid = 0;
        if (lane == 0) {
            float other = partial[c].maximum;
            float maximum = max(m, other);
            if (maximum != -INFINITY) {
                a = exp(m - maximum);
                b = exp(other - maximum);
                mass = a * mass + b * partial[c].mass;
                m = maximum;
                valid = 1;
            }
        }
        a = simd_broadcast_first(a);
        b = simd_broadcast_first(b);
        if (simd_broadcast_first(valid)) sum = a * sum + b * partial[c].sum[lane];
    }
    ((device float2 *)(out + qRow))[lane] = sum / simd_broadcast_first(mass);
}
