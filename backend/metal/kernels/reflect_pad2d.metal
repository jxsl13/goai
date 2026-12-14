#include <metal_stdlib>
using namespace metal;

inline uint reflect_coordinate(int coordinate, int size) {
    int index = abs(coordinate);
    return uint(index < size ? index : (size - 1) - (index - (size - 1)));
}

// Each thread copies one f32 bit pattern. Shape is
// {planes, height, width, outHeight, outWidth, top, left}.
kernel void reflect_pad2d(device const uint *input [[buffer(0)]],
                          device uint *out [[buffer(1)]],
                          constant uint *shape [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
    uint oh = shape[3], ow = shape[4], planeSize = oh * ow;
    if (index >= shape[0] * planeSize) return;
    uint plane = index / planeSize;
    uint y = reflect_coordinate(int((index / ow) % oh) - int(shape[5]), int(shape[1]));
    uint x = reflect_coordinate(int(index % ow) - int(shape[6]), int(shape[2]));
    out[index] = input[(plane * shape[1] + y) * shape[2] + x];
}
