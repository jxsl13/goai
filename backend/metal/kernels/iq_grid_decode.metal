#include <metal_stdlib>
using namespace metal;

constant ushort format [[function_constant(0)]];
constant ushort outputRows [[function_constant(1)]];
constant bool cachedGrid [[function_constant(2)]];
constant ushort lanesPerRow [[function_constant(3)]];

inline uint parity_signs(uint bits) {
    return bits | ((popcount(bits) & 1u) << 7);
}

inline uint read_u16(device const uchar *p) {
    return *(device const ushort *)p;
}

inline uint read_u32(device const uchar *p) {
    return read_u16(p) | (read_u16(p + 2) << 16);
}

inline uchar4 load_grid(device const uchar4 *grid, threadgroup const uchar4 *local, uint index) {
    return cachedGrid ? local[index] : grid[index];
}

inline float signed_dot(float4 x, uchar4 grid, uint signs) {
    uint4 mask = (uint4(signs) << uint4(31, 30, 29, 28)) & 0x80000000u;
    return dot(as_type<float4>(as_type<uint4>(x) ^ mask), float4(grid));
}

inline float ternary_dot(float4 x, uint word) {
    return dot(x, float4((uint4(word) >> uint4(0, 2, 4, 6)) & 3));
}

inline float band_dot(device const uchar *w, uint band, thread const float4 *x,
                      float4 sums, device const uchar4 *grid, threadgroup const uchar4 *local) {
    if (format == 19 || format == 29) {
        uint scale = 0, high = 0;
        float d;
        if (format == 19) {
            high = read_u16(w + 34 + 2 * band);
            scale = (high >> 12) & 7;
            d = float(as_type<half>(ushort(read_u16(w))));
        } else {
            uint a = read_u16(w + 48), b = read_u16(w + 50);
            uint c = read_u16(w + 52), e = read_u16(w + 54);
            d = float(as_type<half>(ushort((a >> 12) | ((b >> 12) << 4) | ((c >> 12) << 8) | (e & 0xf000))));
            scale = read_u16(w + 48 + 2 * (band / 2)) >> (6 * (band % 2));
            high = read_u16(w + 32 + 2 * band);
        }

        float sum = 0;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            uint nibble = (high >> (j * (format == 19 ? 3 : 4)));
            uint index = w[(format == 19 ? 2 : 0) + 4 * band + j] | ((nibble & 7) << 8);
            uint packed = cachedGrid ? ((threadgroup const ushort *)local)[index]
                                     : ((device const ushort *)grid)[index];
            float dot8 = ternary_dot(x[2 * j], packed) + ternary_dot(x[2 * j + 1], packed >> 8);
            bool negative = format == 19 ? (high & 0x8000) != 0 : (nibble & 8) != 0;
            uint factor = format == 19 ? scale : (scale >> (3 * (j / 2))) & 7;
            // The stored ternary values are biased by one.
            sum += (1 + 2 * factor) * (dot8 - (negative ? 1.125f : 0.875f) * sums[j]);
        }
        return sum * d;
    }

    float d = float(as_type<half>(ushort(read_u16(w))));
    uint packed, scale, high, signs;
    if (format == 16 || format == 18) {
        packed = read_u32(w + (format == 16 ? 6 + 8 * band : 66 + 4 * band));
        scale = packed >> 28;
    } else if (format == 21) {
        high = w[66 + band];
        scale = (w[106 + band / 2] >> (4 * (band % 2))) & 15;
    } else {
        scale = w[(format == 17 ? 66 : 74) + band];
        if (format == 22) high = w[66 + band];
    }

    float2 sum = 0;
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) {
        uint i0, i1;
        if (format == 18 || format == 21) {
            uint code = read_u16(w + 2 + 8 * band + 2 * j);
            i0 = code & 255;
            i1 = code >> 8;
            if (format == 18) signs = parity_signs((packed >> (7 * j)) & 127);
            else {
                i0 |= ((high >> (2 * j)) & 1) << 8;
                i1 |= ((high >> (2 * j + 1)) & 1) << 8;
                signs = w[74 + 4 * band + j];
            }
        } else {
            uint index;
            if (format == 16) {
                index = w[2 + 8 * band + j];
                signs = parity_signs((packed >> (7 * j)) & 127);
            } else if (format == 17) {
                uint code = read_u16(w + 2 + 8 * band + 2 * j);
                index = code & 511;
                signs = parity_signs(code >> 9);
            } else {
                index = w[2 + 4 * band + j] | (((high >> (2 * j)) & 3) << 8);
                signs = w[34 + 4 * band + j];
            }
            i0 = 2 * index;
            i1 = i0 + 1;
        }
        float dot8 = signed_dot(x[2 * j], load_grid(grid, local, i0), signs) +
                     signed_dot(x[2 * j + 1], load_grid(grid, local, i1), signs >> 4);
        sum[j / 2] += dot8;
    }
    if (format == 16 || format == 18)
        return d * (0.5f + float(scale)) * (format == 16 ? 0.25f : 0.5f) * (sum.x + sum.y);
    if (format == 21) return d * (1 + 2 * float(scale)) * (sum.x + sum.y);
    return d * 0.25f * dot(sum, float2(0.5f) + float2(scale & 15, scale >> 4));
}

kernel void iq_grid_decode(device const float4 *input [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]], device const uchar4 *grid [[buffer(4)]],
    threadgroup uchar4 *local [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    if (cachedGrid) {
        if (format == 19 || format == 29) {
            for (uint i = tid; i < 2048; i += 32 * groups)
                ((threadgroup ushort *)local)[i] = ((device const ushort *)grid)[i];
        } else {
            const ushort entries = format == 18 ? 256 : format == 16 || format == 21 ? 512 :
                                   format == 17 ? 1024 : 2048;
            for (uint i = tid; i < entries; i += 32 * groups) local[i] = grid[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A SIMD group holds independent row teams. Each lane reuses its input band across several rows.
    uint first = outputRows * ((group * groups + sg) * (32 / lanesPerRow) + lane / lanesPerRow);
    ushort laneInRow = lane % lanesPerRow;
    if (first >= shape.y) return;
    const uint block = format == 16 ? 66 : format == 17 ? 74 :
        format == 18 ? 98 : format == 19 ? 50 : format == 21 ? 110 : format == 22 ? 82 : 56;
    uint rowBytes = block * (shape.x / 256);
    float acc[4] = {};
    for (uint i = laneInRow; i < shape.x / 32; i += lanesPerRow) {
        float4 x[8];
        float4 sum4 = 0;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 8; ++j) x[j] = input[i * 8 + j];
        if (format == 19 || format == 29) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j)
                sum4[j] = dot(x[2 * j] + x[2 * j + 1], float4(1));
        }
        #pragma clang loop unroll(full)
        for (ushort row = 0; row < outputRows; ++row) {
            if (first + row < shape.y) {
                device const uchar *w = weights + ulong(first + row) * rowBytes + (i / 8) * block;
                acc[row] += band_dot(w, i % 8, x, sum4, grid, local);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort row = 0; row < outputRows; ++row) {
        float total = acc[row];
        for (ushort shuffle = lanesPerRow / 2; shuffle > 0; shuffle /= 2)
            total += simd_shuffle_xor(total, shuffle);
        if (laneInRow == 0 && first + row < shape.y) out[first + row] = total;
    }
}
