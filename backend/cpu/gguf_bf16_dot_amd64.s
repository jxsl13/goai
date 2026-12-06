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

#define STORE_ROW_DOT(Z, Y, X, OUT) \
	VEXTRACTF32X8 $1, Z, Y5; \
	VADDPS Y5, Y, Y; \
	VEXTRACTF128 $1, Y, X5; \
	VADDPS X5, X, X; \
	VHADDPS X, X, X; \
	VHADDPS X, X, X; \
	VMOVSS X, OUT

TEXT ·bf16DotRows4(SB), NOSPLIT, $0-40
	MOVQ input+0(FP), AX
	MOVQ weight+8(FP), BX
	MOVQ output+16(FP), CX
	MOVQ blocks+24(FP), DX
	MOVQ rowBytes+32(FP), SI
	LEAQ (BX)(SI*1), R8
	LEAQ (R8)(SI*1), R9
	LEAQ (R9)(SI*1), R10
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3
loopBF16RowDot:
	VMOVDQU32 (AX), Z4
	// VDPBF16PS (weight), Z4, destination. The Go assembler lacks the mnemonics.
	LONG $0x485ef262
	WORD $0x0352
	LONG $0x485ed262
	WORD $0x0852
	LONG $0x485ed262
	WORD $0x1152
	LONG $0x485ed262
	WORD $0x1a52
	ADDQ $64, AX
	ADDQ $64, BX
	ADDQ $64, R8
	ADDQ $64, R9
	ADDQ $64, R10
	DECQ DX
	JNE loopBF16RowDot
	STORE_ROW_DOT(Z0, Y0, X0, 0(CX))
	STORE_ROW_DOT(Z1, Y1, X1, 4(CX))
	STORE_ROW_DOT(Z2, Y2, X2, 8(CX))
	STORE_ROW_DOT(Z3, Y3, X3, 12(CX))
	VZEROUPPER
	RET
