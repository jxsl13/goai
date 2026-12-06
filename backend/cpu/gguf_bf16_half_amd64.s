//go:build goexperiment.simd && bf16half

#include "textflag.h"

TEXT ·checkpointHalfTile(SB), NOSPLIT, $0-32
	MOVQ x+0(FP), AX
	MOVQ weights+8(FP), BX
	MOVQ dst+16(FP), CX
	MOVQ features+24(FP), DX
	VXORPS Z0, Z0, Z0
half_step:
	VCVTPH2PS (BX), Z4
	VBROADCASTSS (AX), Z5
	VFMADD231PS Z4, Z5, Z0
	ADDQ $32, BX
	ADDQ $4, AX
	DECQ DX
	JNE half_step
	VMOVUPS Z0, (CX)
	VZEROUPPER
	RET
