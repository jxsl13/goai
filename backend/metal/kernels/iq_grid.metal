#include <metal_stdlib>
using namespace metal;

constant ushort format [[function_constant(0)]];
constant ushort outputRows [[function_constant(1)]];
constant bool fullGroups [[function_constant(2)]];
constant bool advanceIQ2SBlocks [[function_constant(3)]];
constant bool prebiasedIQ1 [[function_constant(4)]];

inline uint parity_signs(uint bits) {
    return bits | ((popcount(bits) & 1u) << 7);
}

inline uint read_u16(device const uchar *p) {
    return *(device const ushort *)p;
}

inline uint read_u32(device const uchar *p) {
    return read_u16(p) | (read_u16(p + 2) << 16);
}

// The four low bytes become half mantissas in lane order [0, 2, 1, 3].
// IQ1 stores each ternary code multiplied by eight to match the spacing
// of one eighth at 128. Subtracting the bias yields the signed grid.
inline half4 ternary_values(uint word, half bias) {
    const uint2 lanes = (uint2(word, word >> 8) & 0x00ff00ffu) | 0x58005800u;
    half4 decoded = as_type<half4>(lanes) - bias;
    // The compact IQ1_M table stores codes in wire order.
    return format == 29 ? decoded.xzyw : decoded;
}

inline half4 signed_values(half4 values, uint signs) {
    const ushort4 mask = (ushort4(ushort(signs)) << ushort4(15, 13, 14, 12)) & 0x8000;
    return as_type<half4>(as_type<ushort4>(values) ^ mask);
}

inline bool paired_signed_grid() {
    return format == 16 || format == 17 || format == 22;
}

// IQ2's two quartets are adjacent. Each word contains two half lanes:
// sign bits [0,2], [1,3], [4,6], [5,7] in the pre-permuted grid.
inline float paired_signed_dot(thread const float4 *x, threadgroup const uint2 *grid, uint first, uint signs) {
    uint4 packed = uint4(*(threadgroup const packed_uint4 *)(grid + first));
    if (format == 22) {
        // Each pair starts in bits 0 and 2. Multiplication places those
        // signs at bits 15 and 31 of the two packed half lanes.
        uint4 pairs = (uint4(signs) >> uint4(0, 1, 4, 5)) & 5u;
        packed ^= (pairs * 0x20008000u) & 0x80008000u;
    } else {
        // Duplicate the sign byte at bits 10 and 24. Each shift aligns
        // one pair with the sign bits of the two packed half lanes.
        uint bits = signs * 0x01000400u;
        packed ^= (uint4(bits) << uint4(5, 4, 1, 0)) & 0x80008000u;
    }
    return dot(x[0], float4(as_type<half4>(packed.xy))) +
           dot(x[1], float4(as_type<half4>(packed.zw)));
}

inline bool ternary_grid() {
    return format == 19 || format == 29;
}

inline uint iq_block_bytes() {
    return format == 16 ? 66 : format == 17 ? 74 : format == 18 ? 98 :
           format == 19 ? 50 : format == 21 ? 110 : format == 22 ? 82 : 56;
}

struct IQBand {
    float d;
    uint packed, scale, high;
};

inline IQBand read_band(device const uchar *w, uint band) {
    IQBand b = {};
    if (format == 29) {
        // IQ1_M stores the half-precision scale across four high nibbles.
        uint2 scales = *(device const uint2 *)(w + 48);
        uint halfBits = ((scales.x >> 12) & 0x000f) | ((scales.x >> 24) & 0x00f0) |
                        ((scales.y >> 4) & 0x0f00) | ((scales.y >> 16) & 0xf000);
        b.d = float(as_type<half>(ushort(halfBits)));
        b.scale = scales[band / 4] >> (16 * ((band / 2) % 2) + 6 * (band % 2));
        b.high = read_u16(w + 32 + 2 * band);
        return b;
    }
    b.d = float(*(device const half *)w);
    if (format == 16 || format == 18) {
        b.packed = read_u32(w + (format == 16 ? 6 + 8 * band : 66 + 4 * band));
        b.scale = b.packed >> 28;
    } else if (format == 19) {
        b.high = read_u16(w + 34 + 2 * band);
        b.scale = (b.high >> 12) & 7;
    } else if (format == 21) {
        b.high = w[66 + band];
        b.scale = (w[106 + band / 2] >> (4 * (band % 2))) & 15;
    } else {
        b.scale = w[(format == 17 ? 66 : 74) + band];
        if (format == 22) b.high = w[66 + band];
    }
    return b;
}

struct TernaryGroup {
    uint index, factor;
    float bias;
};

inline TernaryGroup ternary_group(device const uchar *w, IQBand b, uint band, ushort j) {
    uint nibble = b.high >> (j * (format == 19 ? 3 : 4));
    uint index = w[(format == 19 ? 2 : 0) + 4 * band + j] | ((nibble & 7) << 8);
    bool negative = format == 19 ? (b.high & 0x8000) != 0 : (nibble & 8) != 0;
    uint factor = format == 19 ? b.scale : (b.scale >> (3 * (j / 2))) & 7;
    // The packed ternary values are biased by one in addition to the signed one-eighth offset.
    return {index, 1 + 2 * factor, negative ? 1.125f : 0.875f};
}

inline uint3 signed_group(device const uchar *w, IQBand b, uint band, ushort j) {
    if (format == 18 || format == 21) {
        uint code = read_u16(w + 2 + 8 * band + 2 * j);
        if (format == 18)
            return uint3(code & 255, code >> 8, parity_signs((b.packed >> (7 * j)) & 127));
        uint lo = (code & 255) | (((b.high >> (2 * j)) & 1) << 8);
        uint hi = (code >> 8) | (((b.high >> (2 * j + 1)) & 1) << 8);
        return uint3(lo, hi, w[74 + 4 * band + j]);
    }

    uint index, signs;
    if (format == 16) {
        index = (read_u32(w + 2 + 8 * band) >> (8 * j)) & 255;
        signs = parity_signs((b.packed >> (7 * j)) & 127);
    } else if (format == 17) {
        uint code = read_u16(w + 2 + 8 * band + 2 * j);
        index = code & 511;
        signs = parity_signs(code >> 9);
    } else {
        index = w[2 + 4 * band + j] | (((b.high >> (2 * j)) & 3) << 8);
        signs = w[34 + 4 * band + j];
    }
    return uint3(2 * index, 2 * index + 1, signs);
}

inline float2 signed_scales(uint scale) {
    if (format == 16 || format == 18)
        return float2((0.5f + float(scale)) * (format == 16 ? 0.25f : 0.5f));
    if (format == 21) return float2(1 + 2 * float(scale));
    return 0.25f * (float2(0.5f) + float2(scale & 15, scale >> 4));
}

inline float band_dot(device const uchar *w, uint band, thread const float4 *x,
                      threadgroup const uint2 *grid) {
    IQBand b = read_band(w, band);
    if (ternary_grid()) {
        float sum = 0;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            TernaryGroup g = ternary_group(w, b, band, j);
            float dot8;
            if (prebiasedIQ1) {
                // IQ1 stages half weights with the smaller bias already subtracted.
                uint4 words = uint4(((threadgroup const packed_uint4 *)grid)[g.index]);
                // IQ1_S shares bit 15 across the band. 0x3400 encodes 0.25 in half precision.
                half correction = format == 19 ? as_type<half>(ushort((b.high >> 15) * 0x3400u))
                                               : (g.bias > 1.0f ? 0.25h : 0.0h);
                dot8 = dot(x[2 * j], float4(as_type<half4>(words.xy) - correction)) +
                       dot(x[2 * j + 1], float4(as_type<half4>(words.zw) - correction));
            } else {
                uint2 words = grid[g.index];
                half bias = half(128.f + g.bias);
                dot8 = dot(x[2 * j], float4(ternary_values(words.x, bias))) +
                       dot(x[2 * j + 1], float4(ternary_values(words.y, bias)));
            }
            sum += g.factor * dot8;
        }
        return sum * b.d;
    }

    float2 sum = 0;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) {
        uint3 g = signed_group(w, b, band, j);
        if (paired_signed_grid()) {
            sum[j / 2] += paired_signed_dot(x + 2 * j, grid, g.x, g.z);
        } else {
            half4 low = signed_values(as_type<half4>(grid[g.x]), g.z);
            half4 high = signed_values(as_type<half4>(grid[g.y]), g.z >> 4);
            sum[j / 2] += dot(x[2 * j], float4(low)) + dot(x[2 * j + 1], float4(high));
        }
    }
    if (format == 16 || format == 18 || format == 21)
        return b.d * signed_scales(b.scale).x * (sum.x + sum.y);
    return b.d * dot(sum, signed_scales(b.scale));
}

inline float4 apply_signs(float4 values, uint signs) {
    uint4 mask = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
    return as_type<float4>(as_type<uint4>(values) ^ mask);
}

inline float4 packed_ternary_values(uint word) {
    return float4((uint4(word) >> uint4(0, 2, 4, 6)) & 3);
}

// Expand a contiguous band in the [N,K] operand consumed by the prefill GEMM.
kernel void iq_grid_expand_f16(device const uchar *weights [[buffer(0)]],
    device half4 *expanded [[buffer(1)]], constant uint2 &shape [[buffer(2)]],
    device const uchar4 *grid [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_threadgroup]]) {
    uint band = 32 * group.x + lane;
    if (band >= shape.x / 32) return;
    uint row = group.y, withinBlock = band % 8;
    device const uchar *w = weights + (ulong(row) * (shape.x / 256) + band / 8) * iq_block_bytes();
    device half4 *out = expanded + ulong(row) * (shape.x / 4) + 8 * band;
    IQBand b = read_band(w, withinBlock);

    if (ternary_grid()) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            TernaryGroup g = ternary_group(w, b, withinBlock, j);
            uint packed = ((device const ushort *)grid)[g.index];
            float scale = b.d * g.factor;
            out[2 * j] = half4(scale * (packed_ternary_values(packed) - g.bias));
            out[2 * j + 1] = half4(scale * (packed_ternary_values(packed >> 8) - g.bias));
        }
    } else {
        float2 scales = b.d * signed_scales(b.scale);
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            uint3 g = signed_group(w, b, withinBlock, j);
            out[2 * j] = half4(scales[j / 2] * apply_signs(float4(grid[g.x]), g.z));
            out[2 * j + 1] = half4(scales[j / 2] * apply_signs(float4(grid[g.y]), g.z >> 4));
        }
    }
}

kernel void iq_grid_decode(device const float4 *input [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]], device const uint2 *grid [[buffer(4)]],
    threadgroup uint2 *local [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    constexpr ushort lanesPerRow = 8;
    const ushort entries = format == 18 ? 256 : format == 16 || format == 21 ? 512 :
                           format == 17 ? 1024 : 2048;
    if (ternary_grid()) {
        // A 32-byte copy holds two prebiased entries or four compact entries.
        const uint copies = prebiasedIQ1 ? entries / 2 : entries / 4;
        device const packed_ulong4 *source = (device const packed_ulong4 *)grid;
        threadgroup packed_ulong4 *dest = (threadgroup packed_ulong4 *)local;
        for (uint i = tid; i < copies; i += 32 * groups) dest[i] = source[i];
    } else if (paired_signed_grid()) {
        device const packed_uint4 *source = (device const packed_uint4 *)grid;
        threadgroup packed_uint4 *pairs = (threadgroup packed_uint4 *)local;
        for (uint i = tid; i < entries / 2; i += 32 * groups) pairs[i] = source[i];
    } else {
        for (uint i = tid; i < entries; i += 32 * groups) local[i] = grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A row consists of eight lanes. Interleave teams in pairs for wide
    // IQ1_S or in fours for IQ2_XXS, IQ2_XS and IQ3_S.
    constexpr ushort teams = 32 / lanesPerRow;
    const bool paired = format == 19 && prebiasedIQ1;
    const bool interleaved = format == 16 || format == 17 || format == 21;
    const ushort stride = paired ? 2 : (interleaved ? teams : 1);
    const bool advance = advanceIQ2SBlocks || paired;
    ushort team = (lane / (lanesPerRow * stride)) * stride + lane % stride;
    ushort laneInRow = (lane / stride) % lanesPerRow;
    uint first = outputRows * ((group * groups + sg) * teams + team);
    if (!fullGroups && first >= shape.y) return;
    const uint block = iq_block_bytes();
    uint rowBytes = block * (shape.x / 256);
    device const uchar *weightBlock = weights + ulong(first) * rowBytes;
    device const float4 *inputBlock = input;
    const uint laneOffset = laneInRow * 8;
    float acc[8] = {};
    for (uint i = laneInRow; i < shape.x / 32; i += lanesPerRow) {
        float4 x[8];
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 8; ++j) {
            float4 value = advance ? inputBlock[laneOffset + j] : input[i * 8 + j];
            x[j] = format == 29 && !prebiasedIQ1 ? value : value.xzyw;
        }
        #pragma clang loop unroll(full)
        for (ushort row = 0; row < outputRows; ++row) {
            if (fullGroups || first + row < shape.y) {
                device const uchar *w = advance ? weightBlock + uint(row) * rowBytes :
                    weights + ulong(first + row) * rowBytes + (i / 8) * block;
                acc[row] += band_dot(w, i % 8, x, local);
            }
        }
        if (advance) {
            weightBlock += block;
            inputBlock += 64;
        }
    }
    #pragma clang loop unroll(full)
    for (ushort row = 0; row < outputRows; ++row) {
        float total = acc[row];
        // Preserve the reduction order within each eight-lane team.
        for (ushort shuffle = lanesPerRow / 2; shuffle > 0; shuffle /= 2) {
            ushort mask = shuffle * stride;
            total += simd_shuffle_xor(total, mask);
        }
        if (laneInRow == 0 && (fullGroups || first + row < shape.y)) out[first + row] = total;
    }
}
