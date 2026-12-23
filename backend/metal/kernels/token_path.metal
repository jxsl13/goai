#include <metal_stdlib>
using namespace metal;

constant ushort embeddingFormat [[function_constant(0)]];

constant uint chunkWidth = 4096;

struct Peak {
    float value;
    uint index;
};

// The earliest index wins a tie, as on the host.
static Peak earliest_peak(Peak local, uint lane, uint group, threadgroup Peak *scratch) {
    float value = simd_max(local.value);
    uint index = simd_min(local.value == value ? local.index : UINT_MAX);
    if (lane == 0) scratch[group] = Peak{value, index};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Peak other = lane < 8 ? scratch[lane] : Peak{-INFINITY, UINT_MAX};
    value = simd_max(other.value);
    index = simd_min(other.value == value ? other.index : UINT_MAX);
    return Peak{value, index};
}

kernel void greedy_chunks(device const float *logits [[buffer(0)]],
                          device Peak *peaks [[buffer(1)]],
                          constant uint &width [[buffer(2)]],
                          threadgroup Peak *scratch [[threadgroup(0)]],
                          uint chunk [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
    Peak local = {-INFINITY, UINT_MAX};
    uint end = min(width, (chunk + 1) * chunkWidth);
    for (uint i = chunk * chunkWidth + tid; i < end; i += 256) {
        if (logits[i] > local.value) local = Peak{logits[i], i};
    }
    Peak best = earliest_peak(local, lane, group, scratch);
    if (tid == 0) peaks[chunk] = best;
}

kernel void greedy_token(device const float *logits [[buffer(0)]],
                         device const Peak *peaks [[buffer(1)]],
                         constant uint &width [[buffer(2)]],
                         device uint *token [[buffer(3)]],
                         threadgroup Peak *scratch [[threadgroup(0)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[simdgroup_index_in_threadgroup]]) {
    Peak local = {-INFINITY, UINT_MAX};
    uint chunks = (width + chunkWidth - 1) / chunkWidth;
    for (uint i = tid; i < chunks; i += 256) {
        if (peaks[i].value > local.value) local = peaks[i];
    }
    Peak best = earliest_peak(local, lane, group, scratch);
    // Like the host scan, a NaN in front or no finite maximum selects zero.
    if (tid == 0) *token = isnan(logits[0]) || best.index >= width ? 0 : best.index;
}

static float q4k(device const uchar *w, uint i) {
    device const half *d = (device const half *)w;
    device const uchar *s = w + 4;
    uint sub = i / 32;
    uint scale = sub < 4 ? s[sub] & 63 : (s[sub + 4] & 15) | ((s[sub - 4] >> 6) << 4);
    uint low = sub < 4 ? s[sub + 4] & 63 : (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
    uchar packed = w[16 + 32 * (sub / 2) + i % 32];
    uint q = sub % 2 ? packed >> 4 : packed & 15;
    float offset = float(d[1]) * float(low);
    return fma(float(d[0]) * float(scale), float(q), -offset);
}

static float q6k(device const uchar *w, uint i) {
    uint half_ = i / 128, band = i % 128 / 32, l = i % 32;
    uchar low = w[64 * half_ + 32 * (band % 2) + l];
    uint high = (w[128 + 32 * half_ + l] >> (2 * band)) & 3;
    int q = int((band < 2 ? low & 15 : low >> 4) | (high << 4)) - 32;
    float scale = float(char(w[192 + i / 16]));
    return float(*(device const half *)(w + 208)) * scale * float(q);
}

// Decode one row of a quantized embedding table, chosen by an earlier kernel.
kernel void gather_token_row(device const uchar *table [[buffer(0)]],
                             device const uint *token [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant uint &width [[buffer(3)]],
                             constant float &scale [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    float value;
    if (embeddingFormat == 8) {
        device const uchar *w = table + (ulong(*token) * (width / 32) + i / 32) * 34;
        value = float(*(device const half *)w) * float(char(w[2 + i % 32]));
    } else {
        uint bytes = embeddingFormat == 12 ? 144 : 210;
        device const uchar *w = table + (ulong(*token) * (width / 256) + i / 256) * bytes;
        value = embeddingFormat == 12 ? q4k(w, i % 256) : q6k(w, i % 256);
    }
    out[i] = value * scale;
}
