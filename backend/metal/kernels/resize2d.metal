#include <metal_stdlib>
using namespace metal;

// Shape is {planes, height, width, outHeight, outWidth, mode}.
kernel void resize2d(device const uint *source [[buffer(0)]],
                     device uint *out [[buffer(1)]],
                     device const uint4 *rows [[buffer(2)]],
                     device const uint4 *cols [[buffer(3)]],
                     constant uint *shape [[buffer(4)]],
                     uint item [[thread_position_in_grid]]) {
    uint oh = shape[3], ow = shape[4], dstPlane = oh * ow;
    if (shape[5] == 2) {
        if (item >= shape[0] * shape[1] * shape[2]) return;
        uint at = (item / shape[2]) * 2 * ow + (item % shape[2]) * 2;
        uint value = source[item];
        out[at] = out[at+1] = out[at+ow] = out[at+ow+1] = value;
        return;
    }
    if (item >= shape[0] * dstPlane) return;
    uint plane = item / dstPlane;
    uint4 y = rows[(item / ow) % oh], x = cols[item % ow];
    uint first = (plane * shape[1] + y.x) * shape[2];
    if (shape[5] != 0) {
        out[item] = source[first + x.x];
        return;
    }
    uint last = (plane * shape[1] + y.y) * shape[2];
    float horizontal0 = as_type<float>(source[first + x.x]) * as_type<float>(x.z) +
                        as_type<float>(source[first + x.y]) * as_type<float>(x.w);
    float horizontal1 = as_type<float>(source[last + x.x]) * as_type<float>(x.z) +
                        as_type<float>(source[last + x.y]) * as_type<float>(x.w);
    out[item] = as_type<uint>(horizontal0 * as_type<float>(y.z) + horizontal1 * as_type<float>(y.w));
}
