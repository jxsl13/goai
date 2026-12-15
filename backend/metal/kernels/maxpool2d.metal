#include <metal_stdlib>
using namespace metal;

struct PoolShape {
    uint planes;
    int height, width, outHeight, outWidth, kernelSize, stride, pad;
};

kernel void maxpool2d(device const uint *source [[buffer(0)]],
                      device uint *result [[buffer(1)]],
                      constant PoolShape &s [[buffer(2)]],
                      uint item [[thread_position_in_grid]]) {
    uint planeSize = uint(s.outHeight) * uint(s.outWidth);
    uint plane = item / planeSize;
    uint pixel = item % planeSize;
    int y = int(pixel / uint(s.outWidth)) * s.stride - s.pad;
    int x = int(pixel % uint(s.outWidth)) * s.stride - s.pad;
    uint base = plane * uint(s.height) * uint(s.width);
    // Integer ordering keeps subnormals intact on devices that flush FP32
    // comparisons. NaNs never win and both signs of zero have the same key.
    uint best = 0xff800000u;
    int bestKey = -0x7f800000;
    for (int iy = max(0, y); iy < min(s.height, y + s.kernelSize); ++iy) {
        uint row = base + uint(iy) * uint(s.width);
        for (int ix = max(0, x); ix < min(s.width, x + s.kernelSize); ++ix) {
            uint v = source[row + uint(ix)];
            int magnitude = int(v & 0x7fffffffu);
            int key = (v & 0x80000000u) != 0u ? -magnitude : magnitude;
            if (magnitude <= 0x7f800000 && key > bestKey) {
                best = v;
                bestKey = key;
            }
        }
    }
    result[item] = best;
}
