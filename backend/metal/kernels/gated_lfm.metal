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

kernel void sigmoid_head_gate(
    device float *attention [[buffer(0)]],
    device const float *gates [[buffer(1)]],
    constant uint2 &shape [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    const uint width = shape.x, stride = shape.y;
    const uint head = index / width;
    const uint offset = stride == 1 ? head : index + (head + 1) * (stride - width);
    const float logit = gates[offset];
    attention[index] *= 1.0f / (1.0f + exp(-logit));
}

struct LiquidWindowArgs {
    uint old_offset;
    uint retained;
};

kernel void update_liquid_window(
    device const float *old_k [[buffer(0)]],
    device const float *old_v [[buffer(1)]],
    device const float *current_k [[buffer(2)]],
    device const float *current_v [[buffer(3)]],
    device float *new_k [[buffer(4)]],
    device float *new_v [[buffer(5)]],
    constant LiquidWindowArgs &args [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if (i < args.retained) {
        new_k[i] = old_k[args.old_offset + i];
        new_v[i] = old_v[args.old_offset + i];
    } else {
        const uint source = i - args.retained;
        new_k[i] = current_k[source];
        new_v[i] = current_v[source];
    }
}
