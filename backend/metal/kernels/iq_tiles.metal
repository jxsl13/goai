// Each SIMD group projects eight output channels for up to eight tokens
// routed to one expert. The host pads the input IDs, never the output.
// start indexes the flattened list in the same order as the decode path.
struct IQShape {
    uint dim, hidden;
    float limit;
};

struct IQTile {
    uint expert, start, count;
    uint rows[8];
};

kernel void iq_gate_tile(device const float *x [[buffer(0)]],
                         device const uchar *gate [[buffer(1)]],
                         device const uchar *up [[buffer(2)]],
                         device const ushort *grid [[buffer(3)]],
                         device const IQTile *routes [[buffer(4)]],
                         device float *out [[buffer(5)]],
                         constant IQShape &s [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    const uint col = group.x * 8 + pos.x;
    device const IQTile &tile = routes[group.y];
    const ulong offset = (ulong(tile.expert) * s.hidden + col) * (s.dim / 256) * 50;
    gate += offset;
    up += offset;
    const uint i0 = tile.rows[pos.y] * s.dim + pos.x;
    const uint i1 = tile.rows[pos.y + 1] * s.dim + pos.x;
    simdgroup_float8x8 sums[2];
    sums[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    sums[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint i = 0; i < s.dim; i += 256, gate += 50, up += 50) {
        for (ushort band = 0; band < 8; band++) {
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; part++) {
                uint base = i + band * 32 + part * 8;
                simdgroup_float8x8 input;
                input.thread_elements()[0] = x[base + i0];
                input.thread_elements()[1] = x[base + i1];
                #pragma clang loop unroll(full)
                for (ushort mat = 0; mat < 2; mat++) {
                    device const uchar *w = mat ? up : gate;
                    ushort h = *(device const ushort *)(w + 34 + 2 * band);
                    ushort index = w[2 + band * 4 + part] | (((h >> (3 * part)) & 7) << 8);
                    float scale = float(*(device const half *)w) * float(2 * ((h >> 12) & 7) + 1);
                    float bias = (h & 0x8000) ? -1.125f : -0.875f;
                    ushort packed = grid[index] >> (2 * pos.y);
                    simdgroup_float8x8 weight;
                    weight.thread_elements()[0] = scale * (float(packed & 3) + bias);
                    weight.thread_elements()[1] = scale * (float((packed >> 2) & 3) + bias);
                    simdgroup_multiply_accumulate(sums[mat], weight, input, sums[mat]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 2; ++j) {
        float g = min(sums[0].thread_elements()[j], s.limit);
        float u = clamp(sums[1].thread_elements()[j], -s.limit, s.limit);
        if (pos.y + j < tile.count) out[(tile.start + pos.y + j) * s.hidden + col] = g / (1.0f + exp(-g)) * u;
    }
}

kernel void iq_down_tile(device const float *x [[buffer(0)]],
                         device const uchar *down [[buffer(1)]],
                         device const float4 *grid [[buffer(2)]],
                         device const IQTile *routes [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant IQShape &s [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    ushort2 pos = fragment_position(lane);
    const uint col = group.x * 8 + pos.x;
    device const IQTile &tile = routes[group.y];
    down += (ulong(tile.expert) * s.dim + col) * (s.hidden / 256) * 98;
    const uint i0 = (tile.start + min(uint(pos.y), tile.count - 1)) * s.hidden + pos.x;
    const uint i1 = (tile.start + min(uint(pos.y + 1), tile.count - 1)) * s.hidden + pos.x;
    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint i = 0; i < s.hidden; i += 256, down += 98) {
        for (ushort band = 0; band < 8; band++) {
            device const ushort *h = (device const ushort *)(down + 66 + band * 4);
            uint word = uint(h[0]) | (uint(h[1]) << 16);
            float scale = float(*(device const half *)down) * (float(word >> 28) + 0.5f) * 0.5f;
            #pragma clang loop unroll(full)
            for (ushort part = 0; part < 4; part++) {
                uint signs = (word >> (7 * part)) & 127;
                signs |= (popcount(signs) & 1) << 7;
                float4 v = grid[down[2 + 8 * band + 2 * part + pos.y / 4]];
                float2 values = pos.y % 4 ? v.zw : v.xy;
                uint2 bits = (uint2(signs) >> (uint2(0, 1) + uint(pos.y))) << 31;
                float2 weights = scale * as_type<float2>(as_type<uint2>(values) ^ bits);
                simdgroup_float8x8 weight, input;
                weight.thread_elements()[0] = weights.x;
                weight.thread_elements()[1] = weights.y;
                uint base = i + band * 32 + part * 8;
                input.thread_elements()[0] = x[base + i0];
                input.thread_elements()[1] = x[base + i1];
                simdgroup_multiply_accumulate(sum, weight, input, sum);
            }
        }
    }
    if (pos.y < tile.count) out[(tile.start + pos.y) * s.dim + col] = sum.thread_elements()[0];
    if (pos.y + 1 < tile.count) out[(tile.start + pos.y + 1) * s.dim + col] = sum.thread_elements()[1];
}
