#include <metal_stdlib>
using namespace metal;

struct Mamba2Shape {
    uint rows, heads, headWidth, groups, taps, inner, conv, projected, reset;
    float eps;
    uint checkpointRows;
};

inline float mamba2_silu(float x) { return x / (1.0f + exp(-x)); }

inline float mamba2_conv_input(device const float *projected, device const float *history,
    constant Mamba2Shape &p, int position, uint channel) {
    if (position < 0) {
        return p.reset ? 0.0f : history[uint(position+int(p.taps)-1)*p.conv+channel];
    }
    return projected[uint(position)*p.projected+p.inner+channel];
}

kernel void mamba2_conv(device const float *projected [[buffer(0)]],
    device const float *filter [[buffer(1)]], device const float *bias [[buffer(2)]],
    device const float *history [[buffer(3)]], device float *next [[buffer(4)]],
    device float *convolved [[buffer(5)]], constant Mamba2Shape &p [[buffer(6)]],
    device float *snapshot [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    uint channel = gid.x, row = gid.y;
    if (channel >= p.conv) return;
    float value = bias[channel];
    for (uint tap = 0; tap < p.taps; ++tap) {
        int position = int(row+tap+1)-int(p.taps);
        float input = mamba2_conv_input(projected,history,p,position,channel);
        value = fma(input,filter[channel*p.taps+tap],value);
    }
    convolved[row*p.conv+channel] = mamba2_silu(value);
    for (uint i = row; i < p.taps-1; i += p.rows) {
        int position = int(p.rows+i+1)-int(p.taps);
        next[i*p.conv+channel] = mamba2_conv_input(projected,history,p,position,channel);
        if (p.checkpointRows) {
            int saved = int(p.checkpointRows+i+1)-int(p.taps);
            snapshot[128*p.inner+i*p.conv+channel] = mamba2_conv_input(projected,history,p,saved,channel);
        }
    }
}

// One SIMD group handles eight neighboring channels and four stripes of
// the 128-dimensional state. Each lane retains its stripe across every
// token in the chunk and can save one intermediate state.
kernel void mamba2_scan(device const float *projected [[buffer(0)]],
    device const float *convolved [[buffer(1)]], device const float *a [[buffer(2)]],
    device const float *skip [[buffer(3)]], device const float *dtBias [[buffer(4)]],
    device float *state [[buffer(5)]], device float *out [[buffer(6)]],
    constant Mamba2Shape &p [[buffer(7)]], device float *snapshot [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = 128, channels = 8, stripes = 4;
    uint head = group.x, column = group.y*channels+lane%channels;
    uint feature = head*p.headWidth+column, stripe = lane/channels;
    uint kvGroup = head/(p.heads/p.groups);
    uint bOffset = p.inner + kvGroup*n, cOffset = bOffset + p.groups*n;
    device float *stateColumn = state + (head*n+stripe)*p.headWidth+column;
    float h[n/stripes];
    for (uint j = 0; j < n/stripes; ++j) h[j] = p.reset ? 0.0f : stateColumn[j*stripes*p.headWidth];
    for (uint row=0; row<p.rows; ++row) {
        device const float *xBC = convolved + row*p.conv;
        float dt = projected[row*p.projected+p.inner+p.conv+head] + dtBias[head];
        float tail = exp(-abs(dt));
        // Preserve the small softplus tail below the precision of log(1 + tail).
        float logTail = tail < 0.0009765625f ? tail * (1.0f - 0.5f * tail) : log(1.0f + tail);
        float delta = max(dt, 0.0f) + logTail;
        float decay = exp(delta*a[head]);
        float x = xBC[feature];
        float dx = delta*x, sum = 0;
        for (uint j=0; j<n/stripes; ++j) {
            uint i = j*stripes+stripe;
            h[j] = fma(xBC[bOffset+i],dx,decay*h[j]);
            sum = fma(xBC[cOffset+i],h[j],sum);
        }
        if (row+1 == p.checkpointRows) {
            device float *saved = snapshot + (head*n+stripe)*p.headWidth+column;
            for (uint j=0; j<n/stripes; ++j) saved[j*stripes*p.headWidth] = h[j];
        }
        sum += simd_shuffle_xor(sum, 8);
        sum += simd_shuffle_xor(sum, 16);
        if (stripe == 0) out[row*p.inner+feature] = fma(skip[head],x,sum);
    }
    for (uint j = 0; j < n/stripes; ++j) stateColumn[j*stripes*p.headWidth] = h[j];
}

kernel void mamba2_gate_norm(device const float *projected [[buffer(0)]],
    device const float *mixer [[buffer(1)]], device const float *gain [[buffer(2)]],
    device float *out [[buffer(3)]], constant Mamba2Shape &p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]]) {
    uint width = p.inner/p.groups, offset = group.x*width;
    device const float *z = projected + group.y*p.projected+offset;
    device const float *y = mixer + group.y*p.inner+offset;
    device float *dst = out + group.y*p.inner+offset;
    float local = 0;
    for (uint i=tid; i<width; i+=threads.x) {
        float gated = y[i]*mamba2_silu(z[i]);
        dst[i] = gated;
        local = fma(gated,gated,local);
    }
    threadgroup float partial[8];
    float sum = simd_sum(local);
    if (lane == 0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float squares = 0;
    for (uint i=0; i<threads.x/32; ++i) squares += partial[i];
    float scale = rsqrt(squares/float(width)+p.eps);
    for (uint i=tid; i<width; i+=threads.x) dst[i] *= scale*gain[offset+i];
}
