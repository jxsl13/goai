#include <metal_stdlib>
using namespace metal;

// Each SIMD group reads one row of 1,152 bytes, 2,048 Q4_K weights, from one
// of eight experts with 512 rows.
kernel void read_experts(device const uchar *w [[buffer(0)]], device uint *out [[buffer(1)]],
                         constant uint *starts [[buffer(2)]], constant uint &interleave [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]], ushort simd [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    uint t = group * 2 + simd;
    uint expert = interleave ? t % 8 : t / 512, row = interleave ? t / 8 : t % 512;
    device const uint4 *data = reinterpret_cast<device const uint4 *>(w + starts[expert] + row * 1152);
    uint4 bits = 0;
    for (uint i = lane; i < 72; i += 32) bits ^= data[i];
    uint result = simd_xor(bits.x ^ bits.y ^ bits.z ^ bits.w);
    if (lane == 0) out[t] = result;
}
