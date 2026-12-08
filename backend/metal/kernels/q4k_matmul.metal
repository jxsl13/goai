#include <metal_stdlib>
using namespace metal;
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
#ifdef ROUTED
                           device const int* tokens [[buffer(4)]],
                           device const int* experts [[buffer(5)]],
#endif
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
  int M=P[0], K=P[1], N=P[2];
  int ni0=(int)tg.x*32, mi0=(int)tg.y*32;
  if (ni0>=N || mi0>=M) return;
  int rowBytes=(K/256)*144;
#ifdef ROUTED
  W += size_t(experts[tg.y]) * N * rowBytes;
#endif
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
#ifdef ROUTED
      if (P[3]) token = tokens[token]; // -1 pads the expert's final tile
#endif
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
        ushort dr=(ushort)W[base] | ((ushort)W[base+1]<<8);
        ushort dmr=(ushort)W[base+2] | ((ushort)W[base+3]<<8);
        float d=float(as_type<half>(dr)), dmin=float(as_type<half>(dmr));
        int sbase=base+4, qbase=base+16;
        int hf=kbase>>5, is=pr*2+hf, sc, mn;
        if (is<4){ sc=W[sbase+is]&63; mn=W[sbase+is+4]&63; }
        else { sc=(W[sbase+is+4]&0xF)|((W[sbase+is-4]>>6)<<4); mn=(W[sbase+is+4]>>4)|((W[sbase+is]>>6)<<4); }
        float dl=d*(float)sc, ml=dmin*(float)mn;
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

#ifdef ROUTED
kernel void expert_swiglu(device float *gate, device const float *up, uint i [[thread_position_in_grid]]) {
    float x = gate[i];
    gate[i] = (x / (1.0f + exp(-x))) * up[i];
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
