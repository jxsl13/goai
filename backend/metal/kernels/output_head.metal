// Greedy logits of a Q6_K output head. The bridge compiles this file behind
// the Q6_K matmul source, so that both use the same row arithmetic.
//
// The plane holds the two high bits of every weight. Each weight is replaced
// by the center of its range, which leaves an error with a known variance.
// Zero rows fill the plane up to a multiple of screenRows.

#define UNROLL _Pragma("clang loop unroll(full)")

constant uint headBlocks [[function_constant(0)]];
constant uint headSubs = headBlocks * 16;
constant uint screenRows = 8;

struct HeadShape {
    uint vocab;
    float step;   // distance between two centers, in units of the scale
    float margin; // standard deviations times the error of one weight
};

// The sum and the energy of the 16 inputs that share a scale.
kernel void head_inputs(device const float4 *x [[buffer(0)]],
                        device float2 *sums [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float4 a = x[4 * i], b = x[4 * i + 1], c = x[4 * i + 2], d = x[4 * i + 3];
    sums[i] = float2(dot(a + b + c + d, float4(1)), dot(a, a) + dot(b, b) + dot(c, c) + dot(d, d));
}

// Two codes in bits 8 and 9 of each half. These are subnormal numbers, so
// the conversion yields code / 65536 without an integer conversion.
static inline float2 code_pair(uint shifted) {
    return float2(as_type<half2>(shifted & 0x03000300u));
}

// Write an upper bound of each logit, and per group of rows the largest lower
// bound. A row whose upper bound is below any lower bound cannot win.
template <uint inputs>
kernel void head_screen(device const float4 *x [[buffer(0)]],
                        device const uint *codes [[buffer(1)]],
                        device const char *scales [[buffer(2)]],
                        device const half *units [[buffer(3)]],
                        device const float2 *sums [[buffer(4)]],
                        device float *upper [[buffer(5)]],
                        device float *lower [[buffer(6)]],
                        constant HeadShape &shape [[buffer(7)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint part = 4 * group + simd, first = part * screenRows;
    if (first >= shape.vocab) return;
    device const uint *w = codes + ulong(first) * headSubs + lane;
    device const char *s = scales + ulong(first) * headSubs + lane;
    device const half *u = units + ulong(first) * headBlocks + lane / 16;
    float total[screenRows][inputs] = {{0}}, variance[screenRows][inputs] = {{0}};
    for (uint b = 0; b < headBlocks; b += 2) {
        uint sub = b * 16 + lane;
        if (headBlocks % 2 != 0 && sub >= headSubs) break; // an odd count leaves half the lanes idle
        float2 in[inputs][8], sum[inputs];
        UNROLL for (uint m = 0; m < inputs; m++) {
            device const float4 *v = x + m * headSubs * 4 + 4 * sub;
            UNROLL for (uint j = 0; j < 4; j++) {
                float4 four = v[j];
                in[m][2 * j] = four.xy;
                in[m][2 * j + 1] = four.zw;
            }
            sum[m] = sums[m * headSubs + sub];
        }
        UNROLL for (uint r = 0; r < screenRows; r++) {
            uint c = w[r * headSubs];
            float2 code[8] = {code_pair(c << 8), code_pair(c << 6), code_pair(c << 4), code_pair(c << 2),
                              code_pair(c), code_pair(c >> 2), code_pair(c >> 4), code_pair(c >> 6)};
            float scale = float(s[r * headSubs]) * float(u[r * headBlocks]);
            UNROLL for (uint m = 0; m < inputs; m++) {
                float2 q = in[m][0] * code[0];
                UNROLL for (uint j = 1; j < 8; j++) q = fma(in[m][j], code[j], q);
                total[r][m] += scale * (65536.0f * (q.x + q.y) - 1.5f * sum[m].x);
                variance[r][m] += scale * scale * sum[m].y;
            }
        }
        w += 32;
        s += 32;
        u += 2;
    }
    float best[inputs];
    UNROLL for (uint m = 0; m < inputs; m++) best[m] = -INFINITY;
    UNROLL for (uint r = 0; r < screenRows; r++) {
        if (first + r >= shape.vocab) continue; // padding
        UNROLL for (uint m = 0; m < inputs; m++) {
            float center = simd_sum(total[r][m]) * shape.step;
            float margin = simd_sum(variance[r][m]);
            margin = shape.margin * sqrt(margin);
            best[m] = max(best[m], center - margin);
            if (lane == 0) upper[m * shape.vocab + first + r] = center + margin;
        }
    }
    uint parts = (shape.vocab + screenRows - 1) / screenRows;
    if (lane == 0) {
        UNROLL for (uint m = 0; m < inputs; m++) lower[m * parts + part] = best[m];
    }
}

typedef decltype(head_screen<1>) head_screen_t;
template [[host_name("head_screen_1")]] kernel head_screen_t head_screen<1>;
template [[host_name("head_screen_2")]] kernel head_screen_t head_screen<2>;

// The largest lower bound of each input.
kernel void head_floor(device const float *lower [[buffer(0)]],
                       device float *floors [[buffer(1)]],
                       constant HeadShape &shape [[buffer(2)]],
                       threadgroup float *scratch [[threadgroup(0)]],
                       uint input [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    uint parts = (shape.vocab + screenRows - 1) / screenRows;
    float best = -INFINITY;
    for (uint i = tid; i < parts; i += 256) best = max(best, lower[input * parts + i]);
    best = simd_max(best);
    if (lane == 0) scratch[simd] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best = simd_max(lane < 8 ? scratch[lane] : -INFINITY);
    if (tid == 0) floors[input] = best;
}

// Replace the upper bounds. Rows that can win get their Q6_K logit, all
// others negative infinity.
kernel void head_exact(device const float *x [[buffer(0)]],
                       device const uchar *weights [[buffer(1)]],
                       device float *logits [[buffer(2)]],
                       device const float *floors [[buffer(3)]],
                       constant HeadShape &shape [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint row = 4 * group.x + 2 * simd;
    if (row >= shape.vocab) return;
    bool pair = row + 1 < shape.vocab;
    device float *out = logits + group.y * shape.vocab + row;
    // One lane reads for all, because it also overwrites the bounds.
    float2 upper = simd_broadcast_first(float2(out[0], pair ? out[1] : -INFINITY));
    bool2 live = upper >= floors[group.y];
    float2 sum = -INFINITY;
    if (any(live)) {
        uint width = headBlocks * 256;
        sum = q6k_dot_rows<0>(x + group.y * width, weights, width, shape.vocab, row, lane);
    }
    if (lane == 0) {
        out[0] = live.x ? sum.x : -INFINITY;
        if (pair) out[1] = live.y ? sum.y : -INFINITY;
    }
}
