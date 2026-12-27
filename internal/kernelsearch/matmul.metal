#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Shape {
    uint m, k, n;
};

// The place of a lane's two elements in an 8 by 8 matrix.
inline ushort2 fragment_position(ushort lane) {
    return ushort2(4 * (lane / 16) + (lane / 2) % 4, 4 * ((lane / 8) % 2) + 2 * (lane % 2));
}

// 32 rows by 8 * Cols columns. With Parts > 1 the SIMD groups split the inner
// dimension and add their results.
template<ushort Cols, ushort Parts>
inline void matrix_tile(device const half *a, device const half *b, device float *out, constant Shape &s,
                        threadgroup float2 *partials, uint row, uint col, ushort simd, ushort lane) {
    constexpr ushort Rows = 4;
    ushort2 xy = fragment_position(lane);
    simdgroup_float8x8 sums[Rows][Cols];
    for (ushort r = 0; r < Rows; r++)
        for (ushort c = 0; c < Cols; c++) sums[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    uint part = Parts > 1 ? simd : 0;
    for (uint j = s.k / Parts * part; j < s.k / Parts * (part + 1); j += 8) {
        simdgroup_half8x8 left[Rows], right[Cols];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < Rows; r++) {
            device const half *p = a + (row + 8 * r + xy.x) * s.k + j + xy.y;
            left[r].thread_elements()[0] = p[0];
            left[r].thread_elements()[1] = p[1];
        }
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < Cols; c++) {
            device const half *p = b + (j + xy.x) * s.n + col + 8 * c + xy.y;
            right[c].thread_elements()[0] = p[0];
            right[c].thread_elements()[1] = p[1];
        }
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < Rows; r++) {
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < Cols; c++)
                simdgroup_multiply_accumulate(sums[r][c], left[r], right[c], sums[r][c]);
        }
    }
    if (Parts > 1) {
        for (ushort r = 0; r < Rows; r++)
            for (ushort c = 0; c < Cols; c++)
                partials[((part * Rows + r) * Cols + c) * 32 + lane] =
                    float2(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
    }
    for (ushort r = 0; r < Rows; r++) {
        for (ushort c = 0; c < Cols; c++) {
            float2 v(sums[r][c].thread_elements()[0], sums[r][c].thread_elements()[1]);
            for (ushort i = 1; i < Parts; i++) v += partials[((i * Rows + r) * Cols + c) * 32 + lane];
            device float *dst = out + (row + 8 * r + xy.x) * s.n + col + 8 * c + xy.y;
            dst[0] = v.x;
            dst[1] = v.y;
        }
    }
}

#define MATRIX_TILE(NAME, COLS, PARTS)                                                                            \
    kernel void NAME(device const half *a [[buffer(0)]], device const half *b [[buffer(1)]],                      \
                     device float *out [[buffer(2)]], constant Shape &s [[buffer(3)]],                            \
                     threadgroup float2 *partials [[threadgroup(0)]], uint2 group [[threadgroup_position_in_grid]], \
                     ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
        uint tile = PARTS > 1 ? group.x : group.x * 2 + simd;                                                     \
        matrix_tile<COLS, PARTS>(a, b, out, s, partials, group.y * 32, tile * 8 * COLS, simd, lane);              \
    }
MATRIX_TILE(matrix_32x32, 4, 1)
MATRIX_TILE(matrix_32x32_split, 4, 4)

#define TENSOR_TILE(NAME, COLS, SCOPE)                                                                            \
    kernel void NAME(device half *a [[buffer(0)]], device half *b [[buffer(1)]], device float *out [[buffer(2)]], \
                     constant Shape &s [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) {             \
        typedef dextents<int32_t, 2> Extents;                                                                     \
        tensor<device half, Extents, tensor_inline> left(a, Extents(s.k, s.m)), right(b, Extents(s.n, s.k));      \
        tensor<device float, Extents, tensor_inline> product(out, Extents(s.n, s.m));                             \
        constexpr auto shape = matmul2d_descriptor(32, COLS, static_cast<int>(dynamic_extent), false, false,      \
                                                   false, matmul2d_descriptor::mode::multiply);                   \
        auto rows = left.slice(0, group.y * 32);                                                                  \
        auto columns = right.slice(group.x * COLS, 0);                                                            \
        auto tile = product.slice(group.x * COLS, group.y * 32);                                                  \
        matmul2d<shape, SCOPE> op;                                                                                \
        op.run(rows, columns, tile);                                                                              \
    }
TENSOR_TILE(tensor_32x64, 64, execution_simdgroup)
TENSOR_TILE(tensor_32x32, 32, execution_simdgroup)
TENSOR_TILE(tensor_32x64_split, 64, execution_simdgroups<4>)
TENSOR_TILE(tensor_32x32_split, 32, execution_simdgroups<4>)
