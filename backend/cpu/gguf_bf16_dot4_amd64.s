//go:build goexperiment.simd && bf16dot4

#include "textflag.h"

#define BF16_REDUCE_STEP(weights, input, expanded, activation, total) \
	VPMOVZXWD weights, expanded; \
	VPSLLD $16, expanded, expanded; \
	VBROADCASTSS input, activation; \
	VFMADD231PS expanded, activation, total

TEXT ·checkpointBF16FourAccumulators(SB), NOSPLIT, $0-32
	MOVQ x+0(FP), AX
	MOVQ weights+8(FP), BX
	MOVQ dst+16(FP), CX
	MOVQ features+24(FP), DX
	SHRQ $2, DX
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
bf16_four_accumulators:
	BF16_REDUCE_STEP(0(BX), 0(AX), Z4, Z8, Z0)
	BF16_REDUCE_STEP(32(BX), 4(AX), Z5, Z9, Z1)
	BF16_REDUCE_STEP(64(BX), 8(AX), Z6, Z10, Z2)
	BF16_REDUCE_STEP(96(BX), 12(AX), Z7, Z11, Z3)
	ADDQ $128, BX
	ADDQ $16, AX
	DECQ DX
	JNE bf16_four_accumulators
	VADDPS Z1, Z0, Z0
	VADDPS Z3, Z2, Z2
	VADDPS Z2, Z0, Z0
	VMOVUPS Z0, (CX)
	VZEROUPPER
	RET
