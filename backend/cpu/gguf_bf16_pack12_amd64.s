//go:build goexperiment.simd && bf16pack12

#include "textflag.h"

DATA ·bf16Pack12NibbleBits+0(SB)/4, $0x00000000
DATA ·bf16Pack12NibbleBits+4(SB)/4, $0x01000000
DATA ·bf16Pack12NibbleBits+8(SB)/4, $0x02000000
DATA ·bf16Pack12NibbleBits+12(SB)/4, $0x03000000
DATA ·bf16Pack12NibbleBits+16(SB)/4, $0x04000000
DATA ·bf16Pack12NibbleBits+20(SB)/4, $0x05000000
DATA ·bf16Pack12NibbleBits+24(SB)/4, $0x06000000
DATA ·bf16Pack12NibbleBits+28(SB)/4, $0x07000000
DATA ·bf16Pack12NibbleBits+32(SB)/4, $0x80000000
DATA ·bf16Pack12NibbleBits+36(SB)/4, $0x81000000
DATA ·bf16Pack12NibbleBits+40(SB)/4, $0x82000000
DATA ·bf16Pack12NibbleBits+44(SB)/4, $0x83000000
DATA ·bf16Pack12NibbleBits+48(SB)/4, $0x84000000
DATA ·bf16Pack12NibbleBits+52(SB)/4, $0x85000000
DATA ·bf16Pack12NibbleBits+56(SB)/4, $0x86000000
DATA ·bf16Pack12NibbleBits+60(SB)/4, $0x87000000
GLOBL ·bf16Pack12NibbleBits(SB), RODATA|NOPTR, $64

// Permute takes the least significant four bits of each lane as the index.
#define PACK12_STEP(low, activation) \
	VPERMD Z16, Z7, Z4; \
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
	VMOVUPS ·bf16Pack12NibbleBits(SB), Z15
	VXORPS Z0, Z0, Z0
pack12_block:
	TESTB $1, (BX)
	JNE pack12_raw
	VPBROADCASTD (BX), Z16
	VPORD Z15, Z16, Z16
	ADDQ $4, BX
	MOVQ $8, R8
pack12_pair:
	VPMOVZXBD 32(BX), Z7
	PACK12_STEP(0(BX), 0(AX))
	VPSRLD $4, Z7, Z7
	PACK12_STEP(16(BX), 4(AX))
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
