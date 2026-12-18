#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Decode the scale and minimum shared by 32 Q4_K or Q5_K values.
inline float2 q4k_factors(device const uchar *block, uint sub) {
    ushort d = ushort(block[0]) | (ushort(block[1]) << 8);
    ushort dmin = ushort(block[2]) | (ushort(block[3]) << 8);
    device const uchar *sc = block + 4;
    uint scale = sub < 4 ? sc[sub] & 63 : (sc[sub+4] & 15) | ((sc[sub-4] >> 6) << 4);
    uint minimum = sub < 4 ? sc[sub+4] & 63 : (sc[sub+4] >> 4) | ((sc[sub] >> 6) << 4);
    return float2(float(as_type<half>(d))*scale, float(as_type<half>(dmin))*minimum);
}

#ifndef ROUTED
// Batched Q4_K matmul on the SIMD matrix units.
//
// Tiling is the whole point. A 32x32 output tile per threadgroup with 128 threads (4 simdgroups):
// the dequantized weight tile is staged ONCE and consumed by all 32 query rows, so each
// dequantization feeds 32*2*64 = 4096 FLOP of matrix work. The first version of this kernel used an
// 8-row tile and measured 12.5x SLOWER than the scalar cooperative path, because rebuilding the
// weight tile per 8 query rows gave no more amortization than the cooperative kernel already had,
// while adding staging and barriers on top.
//
// K is walked in 64-wide chunks. 64 divides the 256-element Q4_K super-block, so a chunk lies
// entirely within one 64-element quarter (constant pr) and covers exactly its two 32-element
// sub-blocks (hf=0 then hf=1), making the scale/min lookup uniform across the chunk.
kernel void qmatmul_q4k_mm(device const float* X [[buffer(0)]],
                           device const uchar* W [[buffer(1)]],
                           device float* O [[buffer(2)]],
                           constant int* P [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
  int M=P[0], K=P[1], N=P[2];
  int ni0=(int)tg.x*32, mi0=(int)tg.y*32;
  if (ni0>=N || mi0>=M) return;
  int rowBytes=(K/256)*144;
  threadgroup float sW[64*32];
  threadgroup float sX[32*64];
  threadgroup float sO[32*32];
  simdgroup_float8x8 acc[4];
  for (short j=0;j<4;j++) acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for (int k0=0; k0<K; k0+=64){
    int sb=k0>>8, pr=(k0>>6)&3;
    for (int idx=(int)tid; idx<32*64; idx+=128){
      int m=idx>>6, kl=idx&63;
      int token = mi0+m;
      sX[idx] = (token >= 0 && mi0+m<M) ? X[token*K + k0 + kl] : 0.0f;
    }
    // Hoist the per-sub-block constants. The previous form recomputed base, d, dmin and the
    // 6-bit scale/min unpack for EVERY element — about 15 operations per weight, of which 12
    // were identical across the 32 elements sharing a sub-block. Each thread now owns one
    // (n, 16-element run) pair, computes those constants once, and pays only the nibble
    // extraction per element. 16 divides 32, so a run never straddles a sub-block boundary
    // and hf is constant within it.
    {
      int n=(int)tid&31, kbase=((int)tid>>5)*16;
      if (ni0+n<N){
        int base=(ni0+n)*rowBytes + sb*144;
        int hf=kbase>>5;
        float2 factors=q4k_factors(W+base,pr*2+hf);
        float dl=factors.x, ml=factors.y;
        int qbase=base+16;
        int qb=qbase+pr*32;
        for (int l=0;l<16;l++){
          int kl=kbase+l; uchar qbyte=W[qb+(kl&31)];
          int nib=(hf==0)?(qbyte&0xF):(qbyte>>4);
          sW[kl*32+n] = dl*(float)nib - ml;
        }
      } else {
        for (int l=0;l<16;l++) sW[(kbase+l)*32+n]=0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk=0; kk<64; kk+=8){
      simdgroup_float8x8 a;
      simdgroup_load(a, sX + (int)sg*8*64 + kk, 64);
      for (short j=0;j<4;j++){
        simdgroup_float8x8 b;
        simdgroup_load(b, sW + kk*32 + j*8, 32);
        simdgroup_multiply_accumulate(acc[j], a, b, acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (short j=0;j<4;j++) simdgroup_store(acc[j], sO + (int)sg*8*32 + j*8, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx=(int)tid; idx<32*32; idx+=128){
    int m=idx>>5, n=idx&31;
    if (mi0+m<M && ni0+n<N) O[(mi0+m)*N + ni0+n] = sO[idx];
  }
}

#else
constant ushort expertQuant [[function_constant(0)]];
constant bool compactExpertTiles [[function_constant(1)]];
constant float expertMXFP4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float expert_mxfp4_scale(uchar e) {
    uint bits = e < 2 ? 0x00200000u << uint(e) : (uint(e) - 1u) << 23;
    return as_type<float>(bits);
}


struct ExpertTile { int expert, first, count; };

// A lane of an Apple SIMD 8x8 matrix owns two adjacent columns.
inline uint2 expert_lane(ushort lane) {
    return uint2(4*(lane/16) + (lane/2)%4, 4*((lane/8)%2) + 2*(lane%2));
}

// Four SIMD groups share a 64-channel weight tile. For a 32-row tile
// each group covers eight rows and all channels. Compact tiles split
// channels instead, with all groups reading the same token rows.
template<ushort tokenRows>
inline void project_expert_tile(device const float *x, device const uchar *w,
                                device float *out, constant int *p,
                                device const int *tokens, device const float *bias, ExpertTile tile,
                                uint group, ushort tid, ushort sg, ushort lane,
                                threadgroup float *weights) {
    constexpr ushort tokenFragments = tokenRows == 32 ? 1 : tokenRows/8;
    constexpr ushort weightFragments = tokenRows < 32 ? 2 : 8;
    int k = p[0], n = p[1], pass = p[2];
    int row0 = tile.first, valid = tile.count;
    int col0 = group*64;
    int wr = tid/2, wk = (tid%2)*16;
    uint mr = tokenRows < 32 ? 0 : sg*8;
    uint nc = tokenRows < 32 ? sg*16 : 0;
    // Each SIMD lane reads two adjacent activation channels. Resolve the
    // routed row once and clamp inactive lanes to the last valid token.
    uint2 coord = expert_lane(lane);
    uint token[tokenFragments];
    for (ushort v = 0; v < tokenFragments; v++) {
        uint r = mr + v*8 + coord.x;
        uint src = row0 + min(r, uint(valid-1));
        token[v] = pass ? tokens[src] : src;
    }
    bool legacy = expertQuant == 2 || expertQuant == 6 || expertQuant == 8;
    bool mxfp4 = expertQuant == 39;
    uint blockSize = legacy || mxfp4 ? 32 : 256;
    uint blockBytes = mxfp4 ? 17 : expertQuant == 2 ? 18 : expertQuant == 6 ? 22 : expertQuant == 8 ? 34 :
                      expertQuant == 13 ? 176 : expertQuant == 14 ? 210 : 144;
    w += (size_t(tile.expert)*n + col0+wr) * (k/blockSize*blockBytes);

    simdgroup_float8x8 acc[tokenFragments][weightFragments];
    #pragma clang loop unroll(full)
    for (ushort a = 0; a < tokenFragments; a++) {
        for (ushort b = 0; b < weightFragments; b++) {
            acc[a][b] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        }
    }

    for (int base = 0; base < k; base += 32) {
        device const uchar *block = w + (base/blockSize)*blockBytes;
        ushort sub = (base/32)%8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mxfp4) {
            float scale = expert_mxfp4_scale(block[0]);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i++) {
                uint inner = wk + i;
                uint q = (block[1+i] >> (wk/4)) & 15;
                uint fragmentIndex = (inner/8)*8 + wr/8;
                weights[fragmentIndex*64 + (inner%8)*8 + wr%8] = scale * expertMXFP4Values[q];
            }
        } else if (legacy) {
            float scale = *(device const half *)block;
            uint high = 0;
            if (expertQuant == 6)
                high = uint(*(device const ushort *)(block+2)) | (uint(*(device const ushort *)(block+4)) << 16);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i++) {
                uint inner = wk+i;
                int q;
                if (expertQuant == 6) {
                    uchar packed = block[6+i];
                    uint low = (packed >> (wk/4)) & 15;
                    q = int(low | (((high >> inner) & 1) << 4)) - 16;
                } else if (expertQuant == 2) {
                    q = int((block[2+i] >> (wk/4)) & 15) - 8;
                } else {
                    q = ((device const char *)(block+2))[inner];
                }
                uint fragmentIndex = (inner/8)*8 + wr/8;
                weights[fragmentIndex*64 + (inner%8)*8 + wr%8] = scale*float(q);
            }
        } else if (expertQuant == 14) {
            ushort halfBlock = sub/4, quarter = sub%4;
            device const uchar *low = block + halfBlock*64 + (quarter%2)*32 + wk;
            device const uchar *high = block + 128 + halfBlock*32 + wk;
            float d = *(device const half *)(block+208);
            float scale = d * float(((device const char *)(block+192))[2*sub+wk/16]);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i++) {
                uint inner = wk+i;
                uint q = ((low[i] >> (4*(quarter/2))) & 15) | (((high[i] >> (2*quarter)) & 3) << 4);
                uint fragmentIndex = (inner/8)*8 + wr/8;
                weights[fragmentIndex*64 + (inner%8)*8 + wr%8] = scale*float(int(q)-32);
            }
        } else {
            float2 factors = q4k_factors(block, sub);
            // Fold the Q4_K high-nibble shift into the shared scale.
            if (expertQuant == 12 && sub%2) factors.x *= 0.0625f;
            device const uchar *packed = block + (expertQuant == 13 ? 48 : 16) + 32*(sub/2) + wk;
            device const uchar *high = block + 16 + wk;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i++) {
                uint inner = wk+i;
                uchar q = sub%2 ? (expertQuant == 12 ? packed[i] & 0xf0 : packed[i] >> 4) : packed[i] & 15;
                if (expertQuant == 13) q |= ((high[i] >> sub) & 1) << 4;
                uint fragmentIndex = (inner/8)*8 + wr/8;
                weights[fragmentIndex*64 + (inner%8)*8 + wr%8] = factors.x*float(q) - factors.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // All threads stage the tile, but a group covering only absent
        // tokens can skip its matrix multiplies.
        if (mr >= uint(valid)) continue;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; j++) {
            simdgroup_float8x8 a[tokenFragments], b[weightFragments];
            for (ushort i = 0; i < tokenFragments; i++) {
                float2 pair = *(device const float2 *)(x + token[i]*k + base + j*8 + coord.y);
                a[i].thread_elements()[0] = pair.x;
                a[i].thread_elements()[1] = pair.y;
            }
            for (ushort i = 0; i < weightFragments; i++) simdgroup_load(b[i], weights+(j*8+nc/8+i)*64, 8);
            for (ushort v = 0; v < tokenFragments; v++) {
                for (ushort u = 0; u < weightFragments; u++) {
                    simdgroup_multiply_accumulate(acc[v][u], a[v], b[u], acc[v][u]);
                }
            }
        }
    }
    if (!mxfp4 && pass < 2 && valid == tokenRows) {
        for (ushort v = 0; v < tokenFragments; v++) {
            for (ushort u = 0; u < weightFragments; u++) {
                simdgroup_store(acc[v][u], out+(row0+mr+8*v)*n+col0+nc+8*u, n);
            }
        }
        return;
    }
    // The up projection consumes and replaces the gate at the same index.
    // Reuse the weight tile after the last matrix multiply.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort v = 0; v < tokenFragments; v++) {
        for (ushort u = 0; u < weightFragments; u++) {
            simdgroup_store(acc[v][u], weights+(mr+8*v)*64+nc+8*u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 4*tid; i < uint(valid)*64; i += 4*128) {
        device float4 *dst = (device float4 *)(out+(row0+i/64)*n+col0+i%64);
        float4 value = *(threadgroup float4 *)(weights+i);
        if (mxfp4) {
            value += *(device const float4 *)(bias + ulong(tile.expert)*n + col0 + i%64);
        }
        if (pass == 2) {
            float4 gate = *dst;
            if (mxfp4) {
                gate = min(gate, 7.f);
                value = clamp(value, -7.f, 7.f) + 1.f;
                value *= gate / (1.f + exp(-1.702f * gate));
            } else {
                value *= gate / (1.f + exp(-gate));
            }
        } else if (pass == 3) {
            value = max(value, 0.f);
            value *= value;
        }
        *dst = value;
    }
}

kernel void moe_expert_mm(device const float *x [[buffer(0)]],
                           device const uchar *w [[buffer(1)]],
                           device float *out [[buffer(2)]],
                           constant int *p [[buffer(3)]],
                           device const int *tokens [[buffer(4)]],
                           device const ExpertTile *tiles [[buffer(5)]],
                           device const float *bias [[buffer(6)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[4*8*64];
    ExpertTile tile = tiles[group.y];
    if (compactExpertTiles && tile.count <= 8) {
        project_expert_tile<8>(x,w,out,p,tokens,bias,tile,group.x,tid,sg,lane,weights);
    } else if (compactExpertTiles && tile.count <= 16) {
        project_expert_tile<16>(x,w,out,p,tokens,bias,tile,group.x,tid,sg,lane,weights);
    } else {
        project_expert_tile<32>(x,w,out,p,tokens,bias,tile,group.x,tid,sg,lane,weights);
    }
}

// The down projection reads compact, contiguous token rows. Each SIMD
// group multiplies sixteen expert channels by up to sixteen token rows.
inline void expert_down_tile(device const float *x, device const uchar *w, device float *out, uint k, uint n,
                             uint valid, ushort lane) {
    const uint blockBytes = expertQuant == 8 ? 34 : 22;
    constexpr ushort rows = 2;
    // Each lane owns two adjacent columns of an 8x8 SIMD matrix.
    // Multiply W by transposed activations, then transpose on store.
    uint2 coord = expert_lane(lane);
    uint row = coord.x, pair = coord.y;
    uint stride = k / 32 * blockBytes;
    w += row * stride;
    simdgroup_float8x8 sum[2][rows];
    for (ushort i = 0; i < 2; ++i)
        for (ushort j = 0; j < rows; ++j)
            sum[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (uint base = 0; base < k; base += 32, w += blockBytes) {
        float scale[2];
        uint high[2];
        for (ushort i = 0; i < 2; ++i) {
            device const ushort *header = (device const ushort *)(w + i * 8 * stride);
            scale[i] = float(as_type<half>(header[0]));
            if (expertQuant == 6) high[i] = uint(header[1]) | (uint(header[2]) << 16);
        }
#pragma clang loop unroll(full)
        for (ushort d = 0; d < 32; d += 8) {
            simdgroup_float8x8 a[rows];
            for (ushort j = 0; j < rows; ++j) {
                uint token = j * 8 + pair;
                a[j].thread_elements()[0] = x[min(token, valid - 1) * k + base + d + row];
                a[j].thread_elements()[1] = x[min(token + 1, valid - 1) * k + base + d + row];
            }
            for (ushort i = 0; i < 2; ++i) {
                device const uchar *block = w + i * 8 * stride;
                float2 values;
                if (expertQuant == 8) {
                    values = float2(*(device const char2 *)(block + 2 + d + pair));
                } else {
                    // Merge the two Q5 high bits into byte positions 4 and 12.
                    ushort lo = *(device const ushort *)(block + 6 + d % 16 + pair);
                    uint bits = high[i] >> (d + pair);
                    ushort q = ((lo >> (4 * (d / 16))) & 0x0f0f) | ((bits & 1) << 4) | ((bits & 2) << 11);
                    values = float2(as_type<uchar2>(q)) - 16.f;
                }
                simdgroup_float8x8 b;
                b.thread_elements()[0] = values.x * scale[i];
                b.thread_elements()[1] = values.y * scale[i];
                for (ushort j = 0; j < rows; ++j)
                    simdgroup_multiply_accumulate(sum[i][j], b, a[j], sum[i][j]);
            }
        }
    }
    for (ushort j = 0; j < rows; ++j) {
        uint token = j * 8 + pair;
        for (ushort i = 0; i < 2; ++i) {
            if (token < valid) out[token * n + row + 8 * i] = sum[i][j].thread_elements()[0];
            if (token + 1 < valid) out[(token + 1) * n + row + 8 * i] = sum[i][j].thread_elements()[1];
        }
    }
}

kernel void moe_expert_down(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device float *out [[buffer(2)]], constant int *p [[buffer(3)]],
                            device const ExpertTile *tiles [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    ExpertTile tile = tiles[group.y];
    uint k = p[0], n = p[1], first = tile.first, valid = tile.count;
    uint col = group.x * 32 + (sg % 2) * 16;
    const uint blockBytes = expertQuant == 8 ? 34 : 22;
    w += (ulong(tile.expert) * n + col) * (k / 32 * blockBytes);
    x += first * k;
    out += first * n + col;
    uint off = 16 * (sg / 2);
    if (off >= valid) return;
    expert_down_tile(x + off * k, w, out + off * n, k, n, min(16u, valid - off), lane);
}

inline void stage_dense_weight(device const uchar *block, device half *dest, ushort sub, ushort wk) {
    if (expertQuant == 14) {
        ushort halfBlock = sub / 4, quarter = sub % 4;
        device const uchar *low = block + halfBlock * 64 + (quarter % 2) * 32 + wk;
        device const uchar *high = block + 128 + halfBlock * 32 + wk;
        float scale = float(*(device const half *)(block + 208)) * float(((device const char *)(block + 192))[2 * sub + wk / 16]);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) {
            uint q = ((low[i] >> (4 * (quarter / 2))) & 15) | (((high[i] >> (2 * quarter)) & 3) << 4);
            dest[i] = half(scale * float(int(q) - 32));
        }
    } else {
        float2 factors = q4k_factors(block, sub);
        device const uchar *packed = block + 16 + 32 * (sub / 2) + wk;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) {
            uint q = sub % 2 ? packed[i] >> 4 : packed[i] & 15;
            dest[i] = half(factors.x * float(q) - factors.y);
        }
    }
}


kernel void expand_quant_rows_f16(device const uchar *w [[buffer(0)]], device half *out [[buffer(1)]],
    constant uint2 &shape [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    uint k = shape.x, n = shape.y;
    uint row = id / (k / 16), col = (id % (k / 16)) * 16;
    if (row >= n) return;
    uint blockBytes = expertQuant == 14 ? 210 : 144;
    device const uchar *block = w + (ulong(row) * (k / 256) + col / 256) * blockBytes;
    stage_dense_weight(block, out + ulong(row) * k + col, (col / 32) % 8, col % 32);
}
kernel void expert_combine(device const float *rows, device const int *assignments,
                           device const float *weights, device float *out,
                           constant uint2 &shape, uint i [[thread_position_in_grid]]) {
    uint token = i / shape.x, feature = i % shape.x;
    float sum = 0;
    for (uint j = 0; j < shape.y; ++j) {
        uint p = token * shape.y + j;
        sum += weights[p] * rows[assignments[p]*shape.x + feature];
    }
    out[i] = sum;
}
#endif
