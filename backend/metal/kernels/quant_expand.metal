#include <metal_stdlib>
using namespace metal;

constant ushort quantFormat [[function_constant(0)]];

struct QuantExpansion {
    uint inputs, outputs, stride, columnOffset;
};

inline uint legacy_q5_high_bits(device const uchar *w) {
    const ushort2 words = *(device const packed_ushort2 *)w;
    return uint(words.x) | (uint(words.y) << 16);
}

kernel void quant_legacy_q5_matvec(device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant int *shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint k = shape[1], n = shape[2], row = group.y, col = 4 * group.x + 2 * simd;
    if (col >= n) return;
    const bool affine = quantFormat == 7;
    const uint blockBytes = affine ? 24 : 22, header = affine ? 4 : 2;
    const uint blocks = k / 32, offset = 4 * (lane % 4);
    const uint4 shift = offset + uint4(0, 1, 2, 3);
    device const float *input = x + ulong(row) * k + offset;
    device const uchar *rows = weights + ulong(col) * blocks * blockBytes;
    float2 sum = 0.0f;
    for (uint block = lane / 4; block < blocks; block += 8) {
        device const float4 *values = (device const float4 *)(input + block * 32);
        const float4 lo = values[0], hi = values[4];
        #pragma clang loop unroll(full)
        for (uint channel = 0; channel < 2; channel++) {
            if (col + channel >= n) break;
            device const uchar *w = rows + (channel * blocks + block) * blockBytes;
            const float scale = *(device const half *)w;
            const uint high = legacy_q5_high_bits(w + header);
            const uint4 packed = uint4(*(device const packed_uchar4 *)(w + header + 4 + offset));
            const float4 a = float4((packed & 15) | (((uint4(high) >> shift) & 1) << 4));
            const float4 b = float4((packed >> 4) | (((uint4(high) >> (shift + 16)) & 1) << 4));
            if (affine) {
                const float minimum = *(device const half *)(w + 2);
                sum[channel] += dot(lo, scale * a + minimum) + dot(hi, scale * b + minimum);
            } else {
                sum[channel] = fma(scale, dot(lo, a - 16.0f) + dot(hi, b - 16.0f), sum[channel]);
            }
        }
    }
    const float2 total = float2(simd_sum(sum.x), simd_sum(sum.y));
    if (lane == 0) {
        out[ulong(row) * n + col] = total.x;
        if (col + 1 < n) out[ulong(row) * n + col + 1] = total.y;
    }
}

constant char iq4Codebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1, 13, 25, 38, 53, 69, 89, 113};

inline float packed_four_dot(uchar4 packed, float4 low, float4 high, float scale, float minimum,
                             threadgroup const half2 *pairs) {
    if (quantFormat == 3)
        return dot(low, scale * float4(packed & 15) + minimum) +
               dot(high, scale * float4(packed >> 4) + minimum);

    float2 p0 = float2(pairs[packed.x]);
    float2 p1 = float2(pairs[packed.y]);
    float2 p2 = float2(pairs[packed.z]);
    float2 p3 = float2(pairs[packed.w]);
    return dot(low, scale * float4(p0.x, p1.x, p2.x, p3.x)) +
           dot(high, scale * float4(p0.y, p1.y, p2.y, p3.y));
}

constant bool packedPair [[function_constant(3)]];

// Each lane reads eight packed bytes and applies them to 16 activations.
kernel void quant_packed_four_decode(device const float4 *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
    threadgroup half2 *pairs [[threadgroup(0)]], uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const bool nonlinear = quantFormat != 3;
    if (nonlinear) {
        // Every pair is exactly representable in half precision.
        for (uint i = tid; i < 256; i += 32 * groups)
            pairs[i] = half2(iq4Codebook[i & 15], iq4Codebook[i >> 4]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ushort rows = quantFormat == 23 ? 2 : 1;
    const ushort lanes = quantFormat == 23 ? 16 : 8;
    const unsigned blockBytes = quantFormat == 3 ? 20 : quantFormat == 20 ? 18 : 136;
    const unsigned blocks = shape.x / (quantFormat == 23 ? 256 : 32);
    const unsigned nBands = shape.x / 32;
    const unsigned bandsPerTeam = lanes / 2;
    const unsigned localLane = lane % lanes, offset = (localLane % 2) * 8;
    const unsigned firstRow = rows * ((group * groups + sg) * (32 / lanes) + lane / lanes);
    if (firstRow >= shape.y) return;

    float acc[2] = {}, second[2] = {};
    for (uint band = localLane / 2; band < nBands; band += bandsPerTeam) {
        float4 low[2], high[2], nextLow[2], nextHigh[2];
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 2; ++part) {
            uint xi = band * 8 + offset / 4 + part;
            low[part] = input[xi];
            high[part] = input[xi + 4];
            if (packedPair) {
                nextLow[part] = input[shape.x / 4 + xi];
                nextHigh[part] = input[shape.x / 4 + xi + 4];
            }
        }
        #pragma clang loop unroll(full)
        for (ushort row = 0; row < rows; ++row) {
            if (firstRow + row >= shape.y) break;
            uint block = quantFormat == 23 ? band / 8 : band;
            uint sub = band % 8;
            device const uchar *w = weights + (ulong(firstRow + row) * blocks + block) * blockBytes;
            const uint header = quantFormat == 3 ? 4 : quantFormat == 20 ? 2 : 8 + 16 * sub;
            float d = *(device const half *)w;
            const float minimum = quantFormat == 3 ? float(*(device const half *)(w + 2)) : 0.0f;
            if (quantFormat == 23) {
                uint lo = (w[4 + sub / 2] >> (4 * (sub % 2))) & 15;
                uint hi = (*(device const ushort *)(w + 2) >> (2 * sub)) & 3;
                d *= float(int(lo | (hi << 4)) - 32);
            }
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 2; ++part) {
                uchar4 packed = *(device const packed_uchar4 *)(w + header + offset + 4 * part);
                acc[row] += packed_four_dot(packed, low[part], high[part], d, minimum, pairs);
                if (packedPair)
                    second[row] += packed_four_dot(packed, nextLow[part], nextHigh[part], d, minimum, pairs);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort row = 0; row < rows; ++row) {
        float total = acc[row];
        for (ushort step = lanes / 2; step > 0; step /= 2)
            total += simd_shuffle_xor(total, step);
        if (localLane == 0 && firstRow + row < shape.y) out[firstRow + row] = total;
        if (packedPair) {
            float other = second[row];
            for (ushort step = lanes / 2; step > 0; step /= 2)
                other += simd_shuffle_xor(other, step);
            if (localLane == 0 && firstRow + row < shape.y) out[shape.y + firstRow + row] = other;
        }
    }
}

inline void expand_low_k(device const uchar *w, device half *out, uint stride, uint band) {
    const uint halfBlock = band / 4, plane = band % 4;
    const uint firstScale = 2 * band;
    const float d = *(device const half *)(w + (quantFormat == 10 ? 80 : 108));
    const float dmin = quantFormat == 10 ? float(*(device const half *)(w + 82)) : 0.0f;
    device const uchar *quants = w + (quantFormat == 10 ? 16 : 32) + 32 * halfBlock;

    for (uint group = 0; group < 2; ++group) {
        const uint si = firstScale + group;
        float scale, minimum = 0.0f;
        if (quantFormat == 10) {
            uchar packed = w[si];
            scale = d * (packed & 15);
            minimum = dmin * (packed >> 4);
        } else {
            uint low = (w[96 + si % 8] >> (4 * (si / 8))) & 15;
            uint high = (w[104 + si % 4] >> (2 * (si / 4))) & 3;
            scale = d * (int(low | (high << 4)) - 32);
        }
        for (uint j = 0; j < 16; ++j) {
            const uint i = 16 * group + j;
            int value = (quants[i] >> (2 * plane)) & 3;
            if (quantFormat == 11) value -= (w[i] & (1u << band)) ? 0 : 4;
            out[ulong(i) * stride] = half(scale * value - minimum);
        }
    }
}

// MLX4 rows on Metal, as mlx4RowLayout in the Go package writes them: the
// K/2 code bytes of a row (the even value in the low nibble), then one
// (scale, bias) bfloat16 pair per 64-value group. A row starts on an 8-byte
// boundary when K/64 is even; otherwise the codes load as two words.
inline uint2 mlx4_codes(device const uchar *row, uint offset, bool aligned) {
    if (aligned) return *(device const uint2 *)(row + offset);
    device const uint *p = (device const uint *)(row + offset);
    return uint2(p[0], p[1]);
}

inline float2 mlx4_params(device const uchar *row, uint blocks, uint group) {
    const uint pair = *(device const uint *)(row + 32 * blocks + 4 * group);
    return float2(as_type<float>(pair << 16), as_type<float>(pair & 0xffff0000u));
}

// Decode one 32-value band per thread. The mixed-precision GEMM reads
// contiguous bands of [N,K]. The half-only GEMM reads transposed [K,N] weights.
kernel void quant_expand_f16(device const uchar *weights [[buffer(0)]],
    device half *expanded [[buffer(1)]], constant QuantExpansion &s [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const bool rowMajor = s.stride == 0;
    if (quantFormat == 1000 && rowMajor) {
        // Each SIMD group expands 1,024 values. Adjacent lanes read one
        // packed word each, then write eight adjacent binary16 weights.
        const uint blocks = s.inputs / 64;
        device const uchar *row = weights + ulong(group.y) * blocks * 36;
        device const uint *codes = (device const uint *)row;
        device half4 *out = (device half4 *)(expanded + ulong(group.y) * s.inputs);
        for (uint part = 0; part < 4; ++part) {
            const uint word = 128 * group.x + 32 * part + lane;
            if (word >= s.inputs / 8) break;
            const float2 params = mlx4_params(row, blocks, word / 8);
            const uint q = codes[word];
            const uint4 shift = uint4(0, 4, 8, 12);
            const float4 lo = float4((uint4(q) >> shift) & 15u);
            const float4 hi = float4((uint4(q >> 16) >> shift) & 15u);
            out[2 * word] = half4(params.x * lo + params.y);
            out[2 * word + 1] = half4(params.x * hi + params.y);
        }
        return;
    }
    const uint column = rowMajor ? group.y : 32 * group.x + lane;
    const uint band = rowMajor ? 32 * group.x + lane : group.y;
    if (column < s.outputs && band < s.inputs / 32) {
        const uint stride = rowMajor ? 1 : s.stride;
        const ulong dest = rowMajor ? ulong(column) * s.inputs + 32 * band :
                           ulong(32 * band) * s.stride + s.columnOffset + column;
        if (quantFormat == 10 || quantFormat == 11) {
            const uint bytes = quantFormat == 10 ? 84 : 110;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 256) + band / 8) * bytes;
            expand_low_k(w, expanded + dest, stride, band % 8);
        } else if (quantFormat == 20 || quantFormat == 23) {
            const uint sub = band % 8;
            device const uchar *w = quantFormat == 20 ?
                weights + (ulong(column) * (s.inputs / 32) + band) * 18 :
                weights + (ulong(column) * (s.inputs / 256) + band / 8) * 136;
            float scale = *(device const half *)w;
            device const uchar *quants = w + 2;
            if (quantFormat == 23) {
                const uint high = (*(device const ushort *)(w + 2) >> (2 * sub)) & 3;
                const uint low = (w[4 + sub / 2] >> (4 * (sub % 2))) & 15;
                scale *= float(int(low | (high << 4)) - 32);
                quants = w + 8 + 16 * sub;
            }
            for (uint j = 0; j < 16; ++j) {
                uchar packed = quants[j];
                expanded[dest + ulong(j) * stride] = half(scale * iq4Codebook[packed & 15]);
                expanded[dest + ulong(j + 16) * stride] = half(scale * iq4Codebook[packed >> 4]);
            }
        } else if (quantFormat == 13) {
            const uint block = band / 8, sub = band % 8;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 256) + block) * 176;
            const float d = *(device const half *)w;
            const float dmin = *(device const half *)(w + 2);
            device const uchar *scales = w + 4;
            const uchar scale = sub < 4 ? scales[sub] & 63 :
                (scales[sub + 4] & 15) | ((scales[sub - 4] >> 6) << 4);
            const uchar minimum = sub < 4 ? scales[sub + 4] & 63 :
                (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
            const float factor = d * scale, offset = dmin * minimum;
            for (uint j = 0; j < 32; j++) {
                uchar low = (w[48 + 32 * (sub / 2) + j] >> (4 * (sub % 2))) & 15;
                uchar high = ((w[16 + j] >> sub) & 1) << 4;
                expanded[dest + ulong(j) * stride] = half(factor * (low | high) - offset);
            }
        } else if (quantFormat == 1000) {
            // MLX4 rows: 32 code bytes per 64 values, the even value of each
            // pair in the low nibble, then the groups' bfloat16 scales and biases.
            const uint blocks = s.inputs / 64;
            device const uchar *row = weights + ulong(column) * blocks * 36;
            const float2 params = mlx4_params(row, blocks, band / 2);
            device const uchar *quants = row + 32 * (band / 2) + 16 * (band % 2);
            for (uint j = 0; j < 16; ++j) {
                const uchar packed = quants[j];
                expanded[dest + ulong(2 * j) * stride] = half(params.x * (packed & 15) + params.y);
                expanded[dest + ulong(2 * j + 1) * stride] = half(params.x * (packed >> 4) + params.y);
            }
        } else if (quantFormat == 6 || quantFormat == 7) {
            const bool affine = quantFormat == 7;
            const uint bytes = affine ? 24 : 22, header = affine ? 4 : 2;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 32) + band) * bytes;
            const float d = *(device const half *)w;
            const uint high = legacy_q5_high_bits(w + header);
            const float minimum = affine ? float(*(device const half *)(w + 2)) : 0.0f;
            for (uint j = 0; j < 32; j++) {
                const uchar packed = w[header + 4 + j % 16];
                const int code = int(((packed >> (4 * (j / 16))) & 15) | (((high >> j) & 1) << 4));
                const float value = affine ? d * code + minimum : d * (code - 16);
                expanded[dest + ulong(j) * stride] = half(value);
            }
        } else {
            const uint bytes = quantFormat == 8 ? 34 : quantFormat == 3 ? 20 : 18;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 32) + band) * bytes;
            const float d = *(device const half *)w;
            for (uint j = 0; j < 32; j++) {
                const uint header = quantFormat == 3 ? 4 : 2;
                const int value = quantFormat == 8 ? int(as_type<char>(w[header + j])) :
                    int((w[header + j % 16] >> (4 * (j / 16))) & 15) - (quantFormat == 3 ? 0 : 8);
                const float minimum = quantFormat == 3 ? float(*(device const half *)(w + 2)) : 0.0f;
                expanded[dest + ulong(j) * stride] = half(d * value + minimum);
            }
        }
    }
}

inline float2 narrow_q5k_affine(uint4 header, ushort band) {
    uchar4 low = as_type<uchar4>(header.y), minLow = as_type<uchar4>(header.z);
    uchar4 upper = as_type<uchar4>(header.w);
    uchar4 scale = band < 4 ? low & 63 : (upper & 15) | ((low >> 6) << 4);
    uchar4 minimum = band < 4 ? minLow & 63 : (upper >> 4) | ((minLow >> 6) << 4);
    return float2(as_type<half2>(header.x)) * float2(scale[band % 4], minimum[band % 4]);
}

// Four independent row teams occupy each SIMD group. Four lanes cover one
// 256-element block and each row team works on two blocks in parallel.
kernel void quant_narrow_q5k_decode(device const float4 *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device float *out [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint blocks = 16, lanesPerTeam = 8, lanesPerBlock = 4;
    constexpr uint blockBytes = 176;
    uint row = group * 8 + sg * 4 + lane / lanesPerTeam;
    ushort localLane = lane % lanesPerTeam;
    ushort chunk = (localLane % lanesPerBlock) * 2;
    device const uchar *rowWeights = weights + ulong(row) * blocks * blockBytes;
    float sum = 0;
    for (uint block = localLane / lanesPerBlock; block < blocks; block += 2) {
        device const uint *w = (device const uint *)(rowWeights + block * blockBytes);
        uint4 header = *(device const uint4 *)w;
        uint2 high = *(device const uint2 *)(w + 4 + chunk);
        #pragma clang loop unroll(full)
        for (ushort pair = 0; pair < 4; ++pair) {
            uint inputOffset = block * 64 + 16 * pair + chunk;
            float2 low = narrow_q5k_affine(header, 2 * pair);
            float2 hi = narrow_q5k_affine(header, 2 * pair + 1);
            #pragma clang loop unroll(full)
            for (ushort word = 0; word < 2; ++word) {
                uint packed = w[12 + 8 * pair + chunk + word];
                uint ql = (packed & 0x0f0f0f0fu) | (((high[word] >> (2 * pair)) & 0x01010101u) << 4);
                uint qh = ((packed >> 4) & 0x0f0f0f0fu) | (((high[word] >> (2 * pair + 1)) & 0x01010101u) << 4);
                float4 lowWeights = low.x * float4(as_type<uchar4>(ql)) - low.y;
                float4 highWeights = hi.x * float4(as_type<uchar4>(qh)) - hi.y;
                sum += dot(input[inputOffset + word], lowWeights) +
                       dot(input[inputOffset + word + 8], highWeights);
            }
        }
    }
    for (ushort step = lanesPerTeam / 2; step > 0; step /= 2)
        sum += simd_shuffle_xor(sum, step);
    if (localLane == 0) out[row] = sum;
}

// MLX4 matrix-vector rows. Four lanes share a 64-value block, each reading
// eight code bytes for sixteen consecutive inputs, so a SIMD group streams
// eight blocks per step for each of its two or four output channels
// (mlx4Channels). The bias multiplies the sum of the inputs, which the lanes
// reuse across channels. Four channels read 2-8% faster for 4096 outputs and
// more on the M2 Pro, and up to 25% slower for 1024, which leaves too few
// threadgroups.
constant ushort mlx4ChannelsValue [[function_constant(1)]];
constant uint mlx4Channels = is_function_constant_defined(mlx4ChannelsValue) ? mlx4ChannelsValue : 2;
// Rows start on 8-byte boundaries when K/64 is even. A compile-time choice
// keeps the 8-byte code loads; testing it per thread cost 10% of the reads.
constant bool mlx4AlignedValue [[function_constant(2)]];
constant bool mlx4Aligned = is_function_constant_defined(mlx4AlignedValue) && mlx4AlignedValue;

kernel void qmatmul_mlx4(device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant int *shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint k = shape[1], n = shape[2], row = group.y, col = mlx4Channels * (2 * group.x + simd);
    if (row >= uint(shape[0]) || col >= n) return;
    const uint blocks = k / 64, part = lane % 4;
    // Address blocks only by adding offsets: subtracting an unsigned offset from
    // a device pointer wraps in 32 bits.
    device const uchar *rows = weights + ulong(col) * blocks * 36;
    // Channels past the last output reuse the first row.
    ulong offset[4];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 4; c++) offset[c] = c < mlx4Channels && col + c < n ? ulong(c) * blocks * 36 : 0;
    device const float4 *input = (device const float4 *)(x + ulong(row) * k) + 4 * part;
    float4 sum = 0.0f;
    for (uint block = lane / 4; block < blocks; block += 8) {
        device const float4 *xi = input + 16 * block;
        const float4 x0 = xi[0], x1 = xi[1], x2 = xi[2], x3 = xi[3];
        const float4 even0 = float4(x0.xz, x1.xz), odd0 = float4(x0.yw, x1.yw);
        const float4 even1 = float4(x2.xz, x3.xz), odd1 = float4(x2.yw, x3.yw);
        const float inputs = dot((x0 + x1) + (x2 + x3), float4(1.0f));
        #pragma clang loop unroll(full)
        for (uint channel = 0; channel < mlx4Channels; channel++) {
            device const uchar *r = rows + offset[channel];
            const uint2 q = mlx4_codes(r, 32 * block + 8 * part, mlx4Aligned);
            const uchar4 q0 = as_type<uchar4>(q.x), q1 = as_type<uchar4>(q.y);
            const float dotq = dot(even0, float4(q0 & 15)) + dot(odd0, float4(q0 >> 4)) +
                               dot(even1, float4(q1 & 15)) + dot(odd1, float4(q1 >> 4));
            const float2 params = mlx4_params(r, blocks, block);
            sum[channel] += params.x * dotq + params.y * inputs;
        }
    }
    float4 total;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < mlx4Channels; c++) total[c] = simd_sum(sum[c]);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < mlx4Channels; c++)
            if (col + c < n) out[ulong(row) * n + col + c] = total[c];
    }
}

// A pair of active streams can share every code and parameter load.
// Each SIMD group produces four channels of both rows. Keep the FP32
// dot products and reduction order of two independent qmatmul_mlx4 calls.
kernel void qmatmul_mlx4_pair(device const float *x [[buffer(0)]],
    device const uchar *weights [[buffer(1)]], device float *out [[buffer(2)]],
    constant int *shape [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint k = shape[1], n = shape[2], col = 8*group + 4*simd;
    const uint blocks = k/64, part = lane%4;
    weights += ulong(col) * blocks * 36;
    float sum[4][2] = {};
    for (uint block = lane/4; block < blocks; block += 8) {
        float4 even0[2], odd0[2], even1[2], odd1[2];
        float inputs[2];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; i++) {
            device const float4 *xi = (device const float4 *)(x + i*k) + 16*block + 4*part;
            const float4 x0 = xi[0], x1 = xi[1], x2 = xi[2], x3 = xi[3];
            even0[i] = float4(x0.xz, x1.xz);
            odd0[i] = float4(x0.yw, x1.yw);
            even1[i] = float4(x2.xz, x3.xz);
            odd1[i] = float4(x2.yw, x3.yw);
            inputs[i] = dot((x0 + x1) + (x2 + x3), float4(1.0f));
        }
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < 4; c++) {
            device const uchar *row = weights + ulong(c)*blocks*36;
            const uint2 q = mlx4_codes(row, 32*block + 8*part, true);
            const uchar4 q0 = as_type<uchar4>(q.x), q1 = as_type<uchar4>(q.y);
            const float4 lo0 = float4(q0 & 15), hi0 = float4(q0 >> 4);
            const float4 lo1 = float4(q1 & 15), hi1 = float4(q1 >> 4);
            const float2 params = mlx4_params(row, blocks, block);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; i++) {
                float dotq = dot(even0[i], lo0) + dot(odd0[i], hi0) +
                             dot(even1[i], lo1) + dot(odd1[i], hi1);
                sum[c][i] += params.x * dotq + params.y * inputs[i];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < 4; c++) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; i++) {
            float total = simd_sum(sum[c][i]);
            if (lane == 0) out[ulong(i)*n + col + c] = total;
        }
    }
}
