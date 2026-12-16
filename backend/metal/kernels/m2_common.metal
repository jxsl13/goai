#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// A lane owns two adjacent columns of an Apple GPU 8x8 matrix fragment.
// Return the row and the first column in that fragment. See MLX's BaseMMAFrag
// in mlx/backend/metal/kernels/steel/gemm/mma.h for the Apple lane layout.
inline ushort2 fragment_position(ushort lane) {
    return ushort2(4 * (lane / 16) + (lane / 2) % 4,
                   4 * ((lane / 8) % 2) + 2 * (lane % 2));
}

constant bool halfKV [[function_constant(2)]];
