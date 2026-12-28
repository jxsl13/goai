// One SIMD group handles a rectangular array of 8x8 result fragments.
// Short output dimensions leave few independent tiles. SIMD groups within a threadgroup can
// split the inner dimension and sum their partials in threadgroup memory.
constant ushort denseTile [[function_constant(6)]];
// Layout 0 has arbitrary strides and tails. Layouts 1 and 2 can load
// aligned pairs, with 2 covering complete tiles. Layout 3 has padded
// inputs and writes only the logical output rectangle.
constant ushort denseLayout [[function_constant(7)]];
constant bool denseAdd [[function_constant(8)]];
constant ushort denseParts [[function_constant(9)]];

struct DenseShape {
    uint m, k, n, bStride;
};

// Each SIMD group reads four adjacent weight columns across eight input
// rows. Groups split the inner dimension to keep the narrow grid occupied.
kernel void dense_matvec_narrow(device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
    constant DenseShape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint columns = 4;
    constexpr uint groups = 16;
    uint col = group.x * columns + lane % columns;
    float sum = 0.0f;
    #pragma clang loop unroll_count(8)
    for (uint k = tid / columns; k < s.k; k += groups * 32 / columns) {
        sum = fma(x[group.y*s.k+k], w[k * s.bStride + col], sum);
    }
    for (ushort distance = columns; distance < 32; distance *= 2) {
        sum += simd_shuffle_xor(sum, distance);
    }
    threadgroup float partials[groups * columns];
    if (lane < columns) partials[simd * columns + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        sum = partials[lane] + partials[lane + 32];
        for (ushort distance = columns; distance < 32; distance *= 2) {
            sum += simd_shuffle_xor(sum, distance);
        }
        if (lane < columns) out[group.y*s.n+col] = sum;
    }
}

// Each threadgroup projects one expert. Preserve dense_matvec_narrow's
// 128 partial sums and both levels of its eight-way reduction.
kernel void packed_router(device const float *x [[buffer(0)]],
    device const float *weights [[buffer(1)]], device float *out [[buffer(2)]],
    uint col [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint groupWords = 18, groups = 2048 / 64;
    weights += col * groups * groupWords;
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < groups / 2; j++) {
        device const float *g = weights + groupWords * (2*j + tid/64);
        uchar code = ((device const uchar *)(g + 2))[tid%64];
        float value = float(code) * g[0] + g[1];
        sum = fma(x[j*128 + tid], value, sum);
    }
    for (ushort d = 1; d < 8; d *= 2) sum += simd_shuffle_xor(sum, d);
    threadgroup float partials[16];
    if (tid % 8 == 0) partials[tid/8] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        sum = partials[tid] + partials[tid + 8];
        for (ushort d = 1; d < 8; d *= 2) sum += simd_shuffle_xor(sum, d);
        if (tid == 0) out[col] = sum;
    }
}

struct RMSNormMatVecShape {
    uint width, outputs;
    float eps;
};

// The narrow projection and the squared inputs cover the same K positions.
// The first group also writes the normalized row for sibling projections.
kernel void rmsnorm_f32_matvec(device const float *x [[buffer(0)]], device const float *gain [[buffer(1)]],
    device const float *w [[buffer(2)]], device float *normalized [[buffer(3)]],
    device float *out [[buffer(4)]], constant RMSNormMatVecShape &s [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort threads = 512, columns = 4;
    uint col = group * columns + lane % columns;
    float2 totals = 0;
    for (uint i = tid / columns; i < s.width; i += threads / columns) {
        float v = x[i];
        totals.x = fma(v, v, totals.x);
        totals.y = fma(v * gain[i], w[i * s.outputs + col], totals.y);
    }
    for (ushort step = columns; step < 32; step *= 2)
        totals += simd_shuffle_xor(totals, step);

    threadgroup float squaresBySubgroup[threads / 32];
    threadgroup float dotBySubgroup[threads / 32 * columns];
    if (lane == 0) squaresBySubgroup[sg] = totals.x;
    if (lane < columns) dotBySubgroup[sg * columns + lane] = totals.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0 && tid >= columns) return;
    float totalSquares = 0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < threads / 32; ++i) totalSquares += squaresBySubgroup[i];
    float scale = rsqrt(totalSquares / float(s.width) + s.eps);
    if (group == 0)
        for (uint i = tid; i < s.width; i += threads) normalized[i] = x[i] * scale * gain[i];
    if (tid < columns) {
        float sum = 0;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < threads / 32; ++i) sum += dotBySubgroup[i * columns + tid];
        out[col] = sum * scale;
    }
}

template<ushort Rows, ushort Cols, bool TailK>
inline void dense_inner(device const float *a, device const float *b, constant DenseShape &s,
                        uint row, uint col, ushort2 xy, uint j,
                        thread simdgroup_float8x8 (&sums)[Rows][Cols]) {
    simdgroup_float8x8 left[Rows], right[Cols];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        // Extra rows in the last tile can read any live row. Their
        // results are discarded at the store.
        uint y = row + 8 * r + xy.x;
        uint base = (denseLayout >= 2 ? y : min(y, s.m - 1)) * s.k;
        uint inner = j + xy.y;
        float2 v;
        if (denseLayout != 0) v = *(device const float2 *)(a + base + inner);
        else if (!TailK) v = float2(*(device const packed_float2 *)(a + base + inner));
        else v = float2(inner < s.k ? a[base + inner] : 0.f,
                        inner + 1 < s.k ? a[base + inner + 1] : 0.f);
        left[r].thread_elements()[0] = v.x;
        left[r].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < Cols; c++) {
        uint base = (j + xy.x) * s.bStride;
        uint x = col + 8 * c;
        float2 v = 0;
        if (denseLayout != 0) v = *(device const float2 *)(b + base + (denseLayout >= 2 ? x : min(x, s.n - 8)) + xy.y);
        else if (!TailK || j + xy.x < s.k) {
            x += xy.y;
            if (col + 8 * (c + 1) <= s.n) v = float2(*(device const packed_float2 *)(b + base + x));
            else v = float2(x < s.n ? b[base + x] : 0.f, x + 1 < s.n ? b[base + x + 1] : 0.f);
        }
        right[c].thread_elements()[0] = v.x;
        right[c].thread_elements()[1] = v.y;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++)
            simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]);
    }
}

template<ushort Rows, ushort Cols>
inline void dense_tile(device const float *a, device const float *b, device float *out,
                       constant DenseShape &s, threadgroup float2 *partials,
                       uint3 group, ushort simd, ushort lane) {
    uint row = group.y * (8 * Rows);
    uint col = (denseParts > 1 ? group.x : group.x * 2 + simd) * (8 * Cols);
    uint part = denseParts > 1 ? simd : 0;
    if (col >= s.n) return;
    ushort2 xy = fragment_position(lane);
    simdgroup_float8x8 sums[Rows][Cols];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++) sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }

    uint tiles = (s.k + 7) / 8;
    uint begin = (tiles * part / denseParts) * 8;
    uint end = (tiles * (part + 1) / denseParts) * 8;
    uint fullEnd = denseLayout != 0 ? end : min(end, s.k & ~7u);
    #pragma clang loop unroll_count(2)
    for (uint j = begin; j < fullEnd; j += 8)
        dense_inner<Rows, Cols, false>(a, b, s, row, col, xy, j, sums);
    if (denseLayout == 0 && fullEnd < end)
        dense_inner<Rows, Cols, true>(a, b, s, row, col, xy, fullEnd, sums);

    if (denseParts > 1) {
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < Rows; r++) {
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < Cols; c++) {
                uint index = ((part * Rows + r) * Cols + c) * 32 + lane;
                partials[index] = float2(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < Rows; r++) {
        uint y = row + 8 * r + xy.x;
        if (denseLayout != 2 && y >= s.m) continue;
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++) {
            uint x = col + 8 * c + xy.y;
            if (denseLayout != 2 && x >= s.n) continue;
            device float *dst = out + y * s.n + x;
            float2 v(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
            if (denseParts > 1) {
                v = 0;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < denseParts; i++) v += partials[((i * Rows + r) * Cols + c) * 32 + lane];
            }
            if (denseLayout == 1 || denseLayout == 2) {
                if (denseAdd) v += *(device const float2 *)dst;
                *(device float2 *)dst = v;
            } else {
                dst[0] = denseAdd ? dst[0] + v.x : v.x;
                if (x + 1 < s.n) dst[1] = denseAdd ? dst[1] + v.y : v.y;
            }
        }
    }
}

kernel void dense_matmul(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                         device float *out [[buffer(2)]], constant DenseShape &s [[buffer(3)]],
                         threadgroup float2 *partials [[threadgroup(0)]],
                         uint3 group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    if (denseTile == 0) dense_tile<1,1>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 1) dense_tile<1,2>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 2) dense_tile<2,2>(a, b, out, s, partials, group, simd, lane);
    else if (denseTile == 3) dense_tile<4,4>(a, b, out, s, partials, group, simd, lane);
    else dense_tile<4,8>(a, b, out, s, partials, group, simd, lane);
}

// A SIMD group accumulates a 32-by-64 output tile in float32.
// Keep the paired half loads contiguous in the matrix fragment layout.
kernel void prefill_half_matmul(device const half *a [[buffer(0)]],
    device const half *b [[buffer(1)]], device half *out [[buffer(2)]],
    constant uint2 &shape [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr ushort rows = 4, columns = 8;
    uint k = shape.x, n = shape.y;
    uint row = group.y * (rows * 8), col = (group.x * 2 + simd) * (columns * 8);
    ushort2 xy = fragment_position(lane);
    simdgroup_float8x8 sums[rows][columns];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < columns; ++c)
            sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    for (uint base = 0; base < k; base += 16) {
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 2; ++part) {
            uint j = base + 8 * part;
            simdgroup_half8x8 left[rows], right[columns];
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < rows; ++r) {
                half2 pair = *(device const half2 *)(a + (row + 8*r + xy.x)*k + j + xy.y);
                left[r].thread_elements()[0] = pair.x;
                left[r].thread_elements()[1] = pair.y;
            }
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < columns; ++c) {
                half2 pair = *(device const half2 *)(b + (j + xy.x)*n + col + 8*c + xy.y);
                right[c].thread_elements()[0] = pair.x;
                right[c].thread_elements()[1] = pair.y;
            }
            #pragma clang loop unroll(full)
            for (ushort r = 0; r < rows; ++r) {
                #pragma clang loop unroll(full)
                for (ushort c = 0; c < columns; ++c)
                    simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < rows; ++r) {
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < columns; ++c) {
            simdgroup_half8x8 tileOut;
            tileOut.thread_elements()[0] = half(sums[r][c].thread_elements()[0]);
            tileOut.thread_elements()[1] = half(sums[r][c].thread_elements()[1]);
            simdgroup_store(tileOut, out + (row + 8*r)*n + col + 8*c, n);
        }
    }
}

struct DensePackShape {
    uint m, k, n, bStride, paddedRows, paddedInner, paddedCols;
};

// A single dispatch packs both operands. Every thread writes one aligned
// float4, including zeros for the extra inner elements and output lanes.
kernel void dense_pack(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                       device float4 *packedA [[buffer(2)]], device float4 *packedB [[buffer(3)]],
                       constant DensePackShape &s [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint aVectors = s.paddedRows * s.paddedInner / 4;
    bool right = id >= aVectors;
    uint offset = 4 * (right ? id - aVectors : id);
    uint pitch = right ? s.paddedCols : s.paddedInner;
    uint row = offset / pitch, col = offset % pitch;
    uint height = right ? s.k : s.m, width = right ? s.n : s.k;
    device const float *source = right ? b : a;
    float4 value = 0;
    if (row < height) {
        uint base = row * (right ? s.bStride : s.k) + col;
        if (col + 3 < width) value = float4(*(device const packed_float4 *)(source + base));
        else {
            for (ushort i = 0; i < 4; i++) if (col + i < width) value[i] = source[base + i];
        }
    }
    if (right) packedB[id - aVectors] = value;
    else packedA[id] = value;
}

// Each Q5_K band holds 32 codes. Combine two adjacent low nibbles
// with their bits from the high plane before applying the band scale.
inline float2 q5_prompt_pair(device const uchar *block, uint band, uint offset) {
    device const uchar *s = block + 4;
    uint scale = band < 4 ? s[band] & 63 : (s[band + 4] & 15) | ((s[band - 4] >> 6) << 4);
    uint bias = band < 4 ? s[band + 4] & 63 : (s[band + 4] >> 4) | ((s[band] >> 6) << 4);
    ushort q = *(device const ushort *)(block + 48 + 32 * (band / 2) + offset) >> (4 * (band % 2));
    ushort h = *(device const ushort *)(block + 16 + offset) >> band;
    ushort pair = (q & 0x0f0f) | ((h & 0x0101) << 4);
    float2 d = float2(*(device const half2 *)block);
    return (d.x * scale) * float2(pair & 255, pair >> 8) - d.y * bias;
}

// One SIMD group reuses each input fragment across 32 outputs. Groups
// of output channels consume disjoint contiguous slices of the input.
template <bool q5, ushort rowTiles = 4>
inline void grouped_prompt(device const float *x, device const uchar *w, device float *y,
                           constant uint *shape, uint3 group, ushort lane) {
    const uint m = shape[0], k = shape[1], n = shape[2], width = shape[3];
    const ushort2 pos = fragment_position(lane);
    constexpr ushort tiles = 4;
    const uint start = group.x * 8 * tiles + pos.x;
    const uint first = group.y * 32;
    const ulong stride = q5 ? ulong(k / 256) * 176 : ulong(k / 32) * 34;
    x += group.z * k;
    w += (group.z * shape[4] + start) * stride;
    simdgroup_float8x8 sum[tiles][rowTiles];
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < tiles; ++c) {
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < rowTiles; ++t) sum[c][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    for (uint b = 0; b < k; b += 32) {
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < 4; ++part) {
            simdgroup_float8x8 input[rowTiles];
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < rowTiles; ++t) {
                uint row = first + 8 * t + pos.y;
                uint j = b + 8 * part + pos.x;
                input[t].thread_elements()[0] = row < m ? x[row * width + j] : 0;
                input[t].thread_elements()[1] = row + 1 < m ? x[(row + 1) * width + j] : 0;
            }
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < tiles; ++c) {
                // Repeat a valid block for masked columns in the final tile.
                device const uchar *block = w + (start + 8 * c < shape[4] ? 8 * c * stride : 0);
                float2 q;
                if (q5) {
                    q = q5_prompt_pair(block + (b / 256) * 176, (b / 32) % 8, 8 * part + pos.y);
                } else {
                    block += (b / 32) * 34;
                    float scale = float(*(device const half *)block);
                    q = scale * float2(*(device const char2 *)(block + 2 + 8 * part + pos.y));
                }
                simdgroup_float8x8 weight;
                weight.thread_elements()[0] = q.x;
                weight.thread_elements()[1] = q.y;
                #pragma clang loop unroll(full)
                for (ushort t = 0; t < rowTiles; ++t)
                    simdgroup_multiply_accumulate(sum[c][t], weight, input[t], sum[c][t]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < tiles; ++c) {
        if (start + c * 8 >= shape[4]) break;
        uint col = group.z * shape[4] + start + c * 8;
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < rowTiles; ++t) {
            uint row = first + 8 * t + pos.y;
            if (row < m) y[row * n + col] = sum[c][t].thread_elements()[0];
            if (row + 1 < m) y[(row + 1) * n + col] = sum[c][t].thread_elements()[1];
        }
    }
}

kernel void grouped_q8_prompt(device const float *x [[buffer(0)]],
                              device const uchar *w [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint *shape [[buffer(3)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    // A short prompt or last-layer query occupies only part of one tile.
    if (shape[0] <= 8) grouped_prompt<false, 1>(x, w, y, shape, group, lane);
    else if (shape[0] <= 16) grouped_prompt<false, 2>(x, w, y, shape, group, lane);
    else grouped_prompt<false>(x, w, y, shape, group, lane);
}

kernel void grouped_q5k_prompt(device const float *x [[buffer(0)]],
                              device const uchar *w [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint *shape [[buffer(3)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    grouped_prompt<true>(x, w, y, shape, group, lane);
}
