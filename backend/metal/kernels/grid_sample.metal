#include <metal_stdlib>
using namespace metal;

// grid_sample: bilinear, zero padding, PyTorch semantics. One thread per grid
// point; it reads the four corners once and loops over the channels.
// shape = {n, c, h, w, points, alignCorners}
kernel void grid_sample(device const float *x [[buffer(0)]],
                        device const float *grid [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint *shape [[buffer(3)]],
                        uint item [[thread_position_in_grid]]) {
    uint n = shape[0], c = shape[1], h = shape[2], w = shape[3], points = shape[4];
    if (item >= n * points) return;
    uint b = item / points, p = item % points;
    float gx = grid[2 * item], gy = grid[2 * item + 1];
    float ix, iy;
    if (shape[5] != 0) {
        ix = (gx + 1.0f) * 0.5f * float(w - 1);
        iy = (gy + 1.0f) * 0.5f * float(h - 1);
    } else {
        ix = ((gx + 1.0f) * float(w) - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * float(h) - 1.0f) * 0.5f;
    }
    float x0 = floor(ix), y0 = floor(iy);
    float fx = ix - x0, fy = iy - y0;
    float weight[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
    int index[4];
    for (int k = 0; k < 4; k++) {
        float xx = x0 + float(k & 1), yy = y0 + float(k >> 1);
        bool inside = xx >= 0.0f && xx < float(w) && yy >= 0.0f && yy < float(h); // false for NaN
        index[k] = inside ? int(yy) * int(w) + int(xx) : 0;
        weight[k] = inside ? weight[k] : 0.0f;
    }
    uint plane = h * w;
    for (uint ch = 0; ch < c; ch++) {
        device const float *src = x + (b * c + ch) * plane;
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            sum += weight[k] * src[index[k]];
        }
        out[(b * c + ch) * points + p] = sum;
    }
}
