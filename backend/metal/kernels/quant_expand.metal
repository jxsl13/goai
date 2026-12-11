#include <metal_stdlib>
using namespace metal;

constant ushort quantFormat [[function_constant(0)]];

struct QuantExpansion {
    uint inputs, outputs, stride, columnOffset;
};

// Decode one 32-value band per thread. Simultaneous stores write adjacent
// columns of the transposed dense [K,N] matrix.
kernel void quant_expand_f16(device const uchar *weights [[buffer(0)]],
    device half *expanded [[buffer(1)]], constant QuantExpansion &s [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint column = 32 * group.x + lane;
    if (column < s.outputs) {
        const uint band = group.y;
        const ulong dest = ulong(32 * band) * s.stride + s.columnOffset + column;
        if (quantFormat == 13) {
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
                expanded[dest + ulong(j) * s.stride] = half(factor * (low | high) - offset);
            }
        } else {
            const uint bytes = quantFormat == 8 ? 34 : 18;
            device const uchar *w = weights + (ulong(column) * (s.inputs / 32) + band) * bytes;
            const float d = *(device const half *)w;
            for (uint j = 0; j < 32; j++) {
                const int value = quantFormat == 8 ? int(as_type<char>(w[2 + j])) :
                    int((w[2 + j % 16] >> (4 * (j / 16))) & 15) - 8;
                expanded[dest + ulong(j) * s.stride] = half(d * value);
            }
        }
    }
}
