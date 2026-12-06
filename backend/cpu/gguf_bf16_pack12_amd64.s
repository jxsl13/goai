//go:build goexperiment.simd && bf16pack12

#include "textflag.h"

DATA ·bf16Pack12NibbleMask+0(SB)/4, $0x87000000
GLOBL ·bf16Pack12NibbleMask(SB), RODATA|NOPTR, $4

// The nibble retains the sign and three low exponent bits. Sign extension
// places the sign at bit 31 before recombining the fixed exponent prefix.
#define PACK12_STEP(shift, low, activation) \
	VPSLLD $shift, Z7, Z4; \
	VPSRAD $4, Z4, Z4; \
	VPANDD Z15, Z4, Z4; \
	VPORD Z16, Z4, Z4; \
	VPMOVZXBD low, Z5; \
	VPSLLD $16, Z5, Z5; \
	VPORD Z5, Z4, Z4; \
	VBROADCASTSS activation, Z5; \
	VFMADD231PS Z4, Z5, Z0

TEXT ·checkpointBF16Pack12Tile(SB), NOSPLIT, $0-32
	MOVQ x+0(FP), AX
	MOVQ packed+8(FP), BX
	MOVQ dst+16(FP), CX
	MOVQ blocks+24(FP), DX
	VPBROADCASTD ·bf16Pack12NibbleMask(SB), Z15
	VXORPS Z0, Z0, Z0
pack12_block:
	TESTB $1, (BX)
	JNE pack12_raw
	VPBROADCASTD (BX), Z16
	ADDQ $4, BX
	MOVQ $8, R8
pack12_pair:
	VPMOVZXBD 32(BX), Z7
	PACK12_STEP(28, 0(BX), 0(AX))
	PACK12_STEP(24, 16(BX), 4(AX))
	ADDQ $48, BX
	ADDQ $8, AX
	DECQ R8
	JNE pack12_pair
	JMP pack12_done
pack12_raw:
	ADDQ $4, BX
	MOVQ $16, R8
pack12_raw_feature:
	VPMOVZXWD (BX), Z4
	VPSLLD $16, Z4, Z4
	VBROADCASTSS (AX), Z5
	VFMADD231PS Z4, Z5, Z0
	ADDQ $32, BX
	ADDQ $4, AX
	DECQ R8
	JNE pack12_raw_feature
pack12_done:
	DECQ DX
	JNE pack12_block
	VMOVUPS Z0, (CX)
	VZEROUPPER
	RET
