#include <metal_stdlib>
using namespace metal;

// Image rows use a host-precomputed angle table shared by every attention
// layer. The trailing channels of each Qwen head are left unchanged.
kernel void qwen_vision_rotary(device float *queries [[buffer(0)]],
    device float *keys [[buffer(1)]], device const float2 *angles [[buffer(2)]],
    constant uint4 &shape [[buffer(3)]], uint index [[thread_position_in_grid]]) {
    const uint qHeads = shape.x, kHeads = shape.y, dim = shape.z, halfRotary = shape.w;
    const uint pairsPerToken = (qHeads + kHeads) * halfRotary;
    const uint row = index / pairsPerToken;
    const uint head = (index % pairsPerToken) / halfRotary;
    const uint pair = index % halfRotary;
    const float2 angle = angles[ulong(row) * halfRotary + pair];
    device float *data = head < qHeads
        ? queries + (ulong(row) * qHeads + head) * dim
        : keys + (ulong(row) * kHeads + head - qHeads) * dim;
    const float a = data[pair], b = data[pair + halfRotary];
    data[pair] = a * angle.x - b * angle.y;
    data[pair + halfRotary] = a * angle.y + b * angle.x;
}
