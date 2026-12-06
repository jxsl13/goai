//go:build goexperiment.simd && bf16pack12

#include "textflag.h"

DATA ·bf16UnpackColumns+0(SB)/4, $0
DATA ·bf16UnpackColumns+4(SB)/4, $1
DATA ·bf16UnpackColumns+8(SB)/4, $2
DATA ·bf16UnpackColumns+12(SB)/4, $3
DATA ·bf16UnpackColumns+16(SB)/4, $16
DATA ·bf16UnpackColumns+20(SB)/4, $17
DATA ·bf16UnpackColumns+24(SB)/4, $18
DATA ·bf16UnpackColumns+28(SB)/4, $19
DATA ·bf16UnpackColumns+32(SB)/4, $4
DATA ·bf16UnpackColumns+36(SB)/4, $5
DATA ·bf16UnpackColumns+40(SB)/4, $6
DATA ·bf16UnpackColumns+44(SB)/4, $7
DATA ·bf16UnpackColumns+48(SB)/4, $20
DATA ·bf16UnpackColumns+52(SB)/4, $21
DATA ·bf16UnpackColumns+56(SB)/4, $22
DATA ·bf16UnpackColumns+60(SB)/4, $23
DATA ·bf16UnpackColumns+64(SB)/4, $8
DATA ·bf16UnpackColumns+68(SB)/4, $9
DATA ·bf16UnpackColumns+72(SB)/4, $10
DATA ·bf16UnpackColumns+76(SB)/4, $11
DATA ·bf16UnpackColumns+80(SB)/4, $24
DATA ·bf16UnpackColumns+84(SB)/4, $25
DATA ·bf16UnpackColumns+88(SB)/4, $26
DATA ·bf16UnpackColumns+92(SB)/4, $27
DATA ·bf16UnpackColumns+96(SB)/4, $12
DATA ·bf16UnpackColumns+100(SB)/4, $13
DATA ·bf16UnpackColumns+104(SB)/4, $14
DATA ·bf16UnpackColumns+108(SB)/4, $15
DATA ·bf16UnpackColumns+112(SB)/4, $28
DATA ·bf16UnpackColumns+116(SB)/4, $29
DATA ·bf16UnpackColumns+120(SB)/4, $30
DATA ·bf16UnpackColumns+124(SB)/4, $31
GLOBL ·bf16UnpackColumns(SB), RODATA|NOPTR, $128

// Low and high word unpacks build two independent vectors of sixteen
// F32 values per feature. Each output accumulates in feature order.
TEXT ·checkpointBF16Unpack32(SB), NOSPLIT, $0-32
	MOVQ x+0(FP), AX
	MOVQ packed+8(FP), BX
	MOVQ dst+16(FP), CX
	MOVQ features+24(FP), DX
	VPXORD Z15, Z15, Z15
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
unpack_32_feature:
	VMOVDQU64 (BX), Z4
	VPUNPCKLWD Z4, Z15, Z5
	VPUNPCKHWD Z4, Z15, Z6
	VBROADCASTSS (AX), Z7
	VFMADD231PS Z5, Z7, Z0
	VFMADD231PS Z6, Z7, Z1
	ADDQ $64, BX
	ADDQ $4, AX
	DECQ DX
	JNE unpack_32_feature
	VMOVUPS ·bf16UnpackColumns(SB), Z4
	VMOVUPS ·bf16UnpackColumns+64(SB), Z5
	VPERMI2PS Z1, Z0, Z4
	VPERMI2PS Z1, Z0, Z5
	VMOVUPS Z4, (CX)
	VMOVUPS Z5, 64(CX)
	VZEROUPPER
	RET
