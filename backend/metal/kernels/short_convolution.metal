#include <metal_stdlib>
using namespace metal;

struct ShortConvArgs {
    uint width;
    uint rows;
    uint taps;
    uint reset;
};

inline float gated_sample(device const float *projected,
                          device const float *history,
                          int row, uint channel,
                          constant ShortConvArgs &args) {
    if (row < 0) {
        return args.reset ? 0.0f : history[(row + int(args.taps) - 1) * args.width + channel];
    }
    const uint offset = uint(row) * (3 * args.width) + channel;
    return projected[offset] * projected[offset + 2 * args.width];
}

kernel void gated_short_convolution(
    device const float *projected [[buffer(0)]],
    device const float *filter [[buffer(1)]],
    device const float *history [[buffer(2)]],
    device float *next_history [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ShortConvArgs &args [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    const uint row = index / args.width;
    const uint channel = index % args.width;
    if (row < args.rows) {
        float sum = 0.0f;
        const uint base = channel * args.taps;
        for (uint tap = 0; tap < args.taps; ++tap) {
            const int src = int(row) + int(tap) - int(args.taps) + 1;
            sum += gated_sample(projected, history, src, channel, args) * filter[base + tap];
        }
        const float gate = projected[row * (3 * args.width) + args.width + channel];
        out[index] = gate * sum;
    } else {
        const int src = int(row) - int(args.taps) + 1;
        next_history[index - args.rows * args.width] = gated_sample(projected, history, src, channel, args);
    }
}
