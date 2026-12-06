//go:build goexperiment.simd && bf16dot

#include "textflag.h"

TEXT ·hasBF16Dot(SB), NOSPLIT, $0-1
	MOVL $7, AX
	XORL CX, CX
	CPUID
	CMPL AX, $1
	JB noBF16Dot
	MOVL $7, AX
	MOVL $1, CX
	CPUID
	SHRL $5, AX
	ANDL $1, AX
	MOVB AL, ret+0(FP)
	RET
noBF16Dot:
	MOVB $0, ret+0(FP)
	RET

TEXT ·bf16DotTile(SB), NOSPLIT, $0-32
	MOVQ input+0(FP), AX
	MOVQ weight+8(FP), BX
	MOVQ output+16(FP), CX
	MOVQ pairs+24(FP), DX
	VXORPS Z0, Z0, Z0
loopBF16Dot:
	VPBROADCASTD (AX), Z1
	// VDPBF16PS (BX), Z1, Z0. Go's assembler does not encode this instruction.
	LONG $0x4876f262
	WORD $0x0352
	ADDQ $4, AX
	ADDQ $64, BX
	DECQ DX
	JNE loopBF16Dot
	VMOVUPS Z0, (CX)
	VZEROUPPER
	RET
