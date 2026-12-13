#include <metal_stdlib>
using namespace metal;

constant bool q3 [[function_constant(0)]];
constant bool fullGroups [[function_constant(1)]];

inline uint4 load_quant_segment(device const uchar *p) {
    if (!q3) return uint4(*(device const packed_uint4 *)p);
    // Q3_K's 110-byte blocks can start just two bytes from word alignment.
    const ushort4 low = *(device const packed_ushort4 *)p;
    const ushort4 high = *(device const packed_ushort4 *)(p + 8);
    return uint4(as_type<uint2>(low), as_type<uint2>(high));
}

inline float4 decode_codes(uint codes) {
    // The byte pairs become half lanes [0, 2, 1, 3]. Adding the exponent
    // of 1024 makes these small integers exactly representable. Subtract
    // the bias in half, including Q3_K's four-point signed offset.
    const uint2 lanes = (uint2(codes, codes >> 8) & 0x00ff00ffu) | 0x64006400u;
    return float4(as_type<half4>(lanes) - half(q3 ? 1028 : 1024));
}

inline float dot_block(device const uchar *w, thread const float4 *x, float2 inputSums,
                       ushort halfBlock, ushort firstPlane, ushort chunk) {
    const uint4 low = load_quant_segment(w + (q3 ? 32 : 16) + 32 * halfBlock + chunk);
    uint4 high;
    if (q3) high = load_quant_segment(w + chunk);

    ushort firstScale = 8 * halfBlock + 2 * firstPlane + chunk / 16;
    float quantSum = 0, minSum = 0;
    #pragma clang loop unroll(full)
    for (ushort plane = 0; plane < 2; ++plane) {
        ushort shift = firstPlane + plane;
        ushort scaleIndex = firstScale + 2 * plane;
        float sum = 0;
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 4; ++part) {
            uint quant = (low[part] >> (2 * shift)) & 0x03030303u;
            if (q3) {
                uint h = (high[part] >> (4 * halfBlock + shift)) & 0x01010101u;
                quant |= h << 2;
            }
            sum += dot(x[4 * plane + part], decode_codes(quant));
        }
        if (q3) {
            uint lowScale = (w[96 + (scaleIndex % 8)] >> (4 * (scaleIndex / 8))) & 15;
            uint highScale = (w[104 + (scaleIndex % 4)] >> (2 * (scaleIndex / 4))) & 3;
            float scale = float(int(lowScale | (highScale << 4)) - 32);
            quantSum += scale * sum;
        } else {
            uint scale = w[scaleIndex];
            quantSum += float(scale & 15) * sum;
            minSum += float(scale >> 4) * inputSums[plane];
        }
    }

    if (q3) return float(*(device const half *)(w + 108)) * quantSum;
    return float(*(device const half *)(w + 80)) * quantSum -
           float(*(device const half *)(w + 82)) * minSum;
}

kernel void low_k_decode(device const float4 *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    constexpr ushort lanesPerTeam = 8;
    const ushort rowsPerTeam = q3 ? 2 : 4;
    const ushort blockBytes = q3 ? 110 : 84;
    const uint blocks = shape.x / 256;
    const uint firstRow = rowsPerTeam * ((group * groups + sg) * (32 / lanesPerTeam) + lane / lanesPerTeam);
    if (!fullGroups && firstRow >= shape.y) return;

    // Each team covers one block per iteration. A lane permutes the input
    // once for all output rows, matching the decode_codes lane order.
    ushort localLane = lane % lanesPerTeam;
    ushort halfBlock = localLane / 4;
    ushort firstPlane = localLane & 2;
    ushort chunk = (localLane % 2) * 16;
    float acc[4] = {};
    for (uint block = 0; block < blocks; ++block) {
        float4 x[8];
        float2 inputSums = 0;
        #pragma clang loop unroll(full)
        for (ushort plane = 0; plane < 2; ++plane) {
            uint offset = block * 64 + 32 * halfBlock + 8 * (firstPlane + plane) + chunk / 4;
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; ++part) {
                float4 value = input[offset + part];
                x[4 * plane + part] = value.xzyw;
                if (!q3) inputSums[plane] += dot(value, float4(1));
            }
        }
        #pragma clang loop unroll(full)
        for (ushort row = 0; row < rowsPerTeam; ++row) {
            if (fullGroups || firstRow + row < shape.y) {
                device const uchar *w = weights + (ulong(firstRow + row) * blocks + block) * blockBytes;
                acc[row] += dot_block(w, x, inputSums, halfBlock, firstPlane, chunk);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort row = 0; row < rowsPerTeam; ++row) {
        float total = acc[row];
        for (ushort step = lanesPerTeam / 2; step > 0; step /= 2)
            total += simd_shuffle_xor(total, step);
        if (localLane == 0 && (fullGroups || firstRow + row < shape.y))
            out[firstRow + row] = total;
    }
}
