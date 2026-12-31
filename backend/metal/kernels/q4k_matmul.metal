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

// Each SIMD group computes eight rows. When the entire expert tile
// fits in those rows, split its 64 channels across the four groups.
// Larger tiles split rows instead, skipping unused groups after staging.
template<ushort tokenRows, bool dense = false>
inline void project_quant_tile(device const float *x, device const uchar *w,
                                device float *out, int k, int n, int pass,
                                device const int *tokens, device const float *bias, ExpertTile tile,
                                uint group, ushort tid, ushort sg, ushort lane,
                                threadgroup float *weights) {
    constexpr ushort weightFragments = tokenRows == 8 ? 2 : 8;
    int row0 = tile.first, valid = tile.count;
    int col0 = group*64;
    int wr = tid/2, wk = (tid%2)*16;
    uint mr = tokenRows == 8 ? 0 : sg*8;
    uint nc = tokenRows == 8 ? sg*16 : 0;
    // Each SIMD lane reads two adjacent activation channels. Resolve the
    // routed row once and clamp inactive lanes to the last valid token.
    uint2 coord = expert_lane(lane);
    uint src = row0 + min(mr + coord.x, uint(valid-1));
    uint token = pass ? tokens[src] : src;
    bool legacy = expertQuant == 2 || expertQuant == 6 || expertQuant == 8;
    bool mxfp4 = expertQuant == 39;
    bool mlx4 = expertQuant == 1000;
    uint blockSize = legacy || mxfp4 ? 32 : mlx4 ? 64 : 256;
    uint blockBytes = mxfp4 ? 17 : expertQuant == 2 ? 18 : expertQuant == 6 ? 22 : expertQuant == 8 ? 34 :
                      expertQuant == 13 ? 176 : expertQuant == 14 ? 210 : mlx4 ? 36 : 144;
    w += (size_t(tile.expert)*n + col0+wr) * (k/blockSize*blockBytes);

    simdgroup_float8x8 acc[weightFragments];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < weightFragments; i++) {
        acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }

    for (int base = 0; base < k; base += 32) {
        device const uchar *block = w + (base/blockSize)*blockBytes;
        ushort sub = (base/32)%8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mlx4) {
            // Expert blocks begin with parameters. Dense MLX4 rows keep
            // all parameters after the K/2 packed code bytes.
            device const uchar *params = dense ? w + k/2 + 4*(base/64) : block;
            uint pair = *(device const uint *)params;
            float scale = as_type<float>(pair << 16);
            float offset = as_type<float>(pair & 0xffff0000u);
            device const uchar *codes = (dense ? w + base/2 : block + 4 + (base % 64)/2) + wk/2;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i++) {
                uint inner = wk + i;
                uint q = (codes[i/2] >> (4*(i%2))) & 15;
                uint fragmentIndex = (inner/8)*8 + wr/8;
                weights[fragmentIndex*64 + (inner%8)*8 + wr%8] = scale*float(q) + offset;
            }
        } else if (mxfp4) {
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
            simdgroup_float8x8 a, b[weightFragments];
            float2 pair = *(device const float2 *)(x + token*k + base + j*8 + coord.y);
            a.thread_elements()[0] = pair.x;
            a.thread_elements()[1] = pair.y;
            for (ushort i = 0; i < weightFragments; i++) simdgroup_load(b[i], weights+(j*8+nc/8+i)*64, 8);
            for (ushort i = 0; i < weightFragments; i++) {
                simdgroup_multiply_accumulate(acc[i], a, b[i], acc[i]);
            }
        }
    }
    if (!mxfp4 && pass < 2 && valid == tokenRows) {
        for (ushort i = 0; i < weightFragments; i++) {
            simdgroup_store(acc[i], out+(row0+mr)*n+col0+nc+8*i, n);
        }
        return;
    }
    // The up projection consumes and replaces the gate at the same index.
    // Reuse the weight tile after the last matrix multiply.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < weightFragments; i++) {
        simdgroup_store(acc[i], weights+mr*64+nc+8*i, 64);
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

#if DIRECT_EXPERT_TILES
// Compute W times X-transpose so a lane owns two consecutive K values
// from the same output channel. Each SIMD group projects 16 channels for
// eight tokens without staging weights or synchronizing with other groups.
template<bool q40>
inline void direct_expert_tile(device const float *x, device const uchar *w, device float *out,
                            int k, int n, int pass, device const int *tokens, ExpertTile tile,
                            uint group, ushort sg, ushort lane) {
    uint2 coord = expert_lane(lane);
    const uint last = uint(tile.count - 1);
    uint src0 = tile.first + min(coord.y, last);
    uint src1 = tile.first + min(coord.y + 1, last);
    // Down reads the grouped activations. Gate and up gather input rows.
    uint t0 = pass ? tokens[src0] : src0;
    uint t1 = pass ? tokens[src1] : src1;
    uint col = group * 64 + sg * 16 + coord.x;
    constexpr uint blockSize = q40 ? 32 : 64;
    constexpr uint blockBytes = q40 ? 18 : 36;
    uint stride = k / blockSize * blockBytes;
    w += (ulong(tile.expert) * n + col) * stride;
    simdgroup_float8x8 acc[2];
    for (ushort i = 0; i < 2; i++) acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint base = 0; base < uint(k); base += blockSize) {
        float scale[2], bias[2];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 2; i++) {
            if (q40) {
                scale[i] = float(*(device const half *)(w + 8*i*stride));
            } else {
                uint pair = *(device const uint *)(w + 8*i*stride);
                scale[i] = as_type<float>(pair << 16);
                bias[i] = as_type<float>(pair & 0xffff0000u);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < blockSize/8; j++) {
            simdgroup_float8x8 a, b;
            b.thread_elements()[0] = x[t0*k + base + j*8 + coord.x];
            b.thread_elements()[1] = x[t1*k + base + j*8 + coord.x];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 2; i++) {
                if (q40) {
                    // Adjacent Q4_0 codes occupy the same nibble in
                    // consecutive bytes. The high nibbles start at K+16.
                    ushort packed = *(device const ushort *)(w + 8*i*stride + 2 + (j%2)*8 + coord.y);
                    ushort pair = packed >> (4*(j/2));
                    a.thread_elements()[0] = scale[i] * float(int(pair & 15)-8);
                    a.thread_elements()[1] = scale[i] * float(int((pair >> 8) & 15)-8);
                } else {
                    uchar q = w[8*i*stride + 4 + j*4 + coord.y/2];
                    a.thread_elements()[0] = scale[i] * float(q & 15) + bias[i];
                    a.thread_elements()[1] = scale[i] * float(q >> 4) + bias[i];
                }
                simdgroup_multiply_accumulate(acc[i], a, b, acc[i]);
            }
        }
        w += blockBytes;
    }
    // A clamped token can supply input twice, but only its live lane writes.
    for (ushort i = 0; i < 2; i++) {
        float2 result = float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
        for (ushort j = 0; j < 2; j++) {
            if (coord.y + j > last) continue;
            device float *dst = out + (tile.first + coord.y + j)*n + col + 8*i;
            float value = result[j];
            if (pass == 2) {
                float gate = *dst;
                value *= gate / (1.f + exp(-gate));
            } else if (pass == 3) {
                value = max(value, 0.f);
                value *= value;
            }
            *dst = value;
        }
    }
}
#endif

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
#if DIRECT_EXPERT_TILES
    if (expertQuant == 2 && tile.count <= 8) {
        direct_expert_tile<true>(x, w, out, p[0], p[1], p[2], tokens, tile, group.x, sg, lane);
        return;
    }
    if (expertQuant == 1000 && tile.count <= 8) {
        direct_expert_tile<false>(x, w, out, p[0], p[1], p[2], tokens, tile, group.x, sg, lane);
        return;
    }
#endif
    if (tile.count <= 8) {
        project_quant_tile<8>(x,w,out,p[0],p[1],p[2],tokens,bias,tile,group.x,tid,sg,lane,weights);
    } else {
        project_quant_tile<32>(x,w,out,p[0],p[1],p[2],tokens,bias,tile,group.x,tid,sg,lane,weights);
    }
}

// A dense product has one bank and contiguous token rows. Reuse the
// projection tile's FP32 dequantization, accumulation and tail stores.
kernel void quant_prefill_f32(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                           device float *out [[buffer(2)]], constant int *shape [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[32*64];
    int first = int(group.y)*32;
    ExpertTile tile = {0, first, min(32, shape[2]-first)};
    project_quant_tile<32, true>(x,w,out,shape[0],shape[1],0,nullptr,nullptr,tile,group.x,tid,sg,lane,weights);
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
