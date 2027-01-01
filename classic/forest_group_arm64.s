//go:build !purego && !race

#include "textflag.h"
#include "go_asm.h"

// Keep a leaf stationary while its peers descend. HI selects the
// right child for greater and unordered comparisons.
#define ADVANCE(P, ROW, V) \
	MOVWU forestNode_feature(P), R22; \
	FMOVD forestNode_value(P), V; \
	MOVWU forestNode_left(P), R23; \
	MOVD ROW(R1), R26; \
	FMOVD (R26)(R22<<3), F22; \
	ORR R23, R4, R4; \
	CMP $0, R23; \
	FCCMPD NE, V, F22, $0; \
	CINC HI, R23, R24; \
	ADD R24<<4, P, P

// Process a positive multiple of 16 rows. Return false on very deep
// paths so the caller can compact away finished rows instead.
TEXT ·walkGroup(SB), NOSPLIT, $0-33
	MOVD nodes+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD out+16(FP), R2
	MOVD count+24(FP), R3
batch:
	MOVD $64, R25
	MOVD R0, R5
	MOVD R0, R6
	MOVD R0, R7
	MOVD R0, R8
	MOVD R0, R9
	MOVD R0, R10
	MOVD R0, R11
	MOVD R0, R12
	MOVD R0, R13
	MOVD R0, R14
	MOVD R0, R15
	MOVD R0, R16
	MOVD R0, R17
	MOVD R0, R19
	MOVD R0, R20
	MOVD R0, R21
level:
	MOVD ZR, R4
	ADVANCE(R5, 0, F0)
	ADVANCE(R6, 24, F1)
	ADVANCE(R7, 48, F2)
	ADVANCE(R8, 72, F3)
	ADVANCE(R9, 96, F4)
	ADVANCE(R10, 120, F5)
	ADVANCE(R11, 144, F6)
	ADVANCE(R12, 168, F7)
	ADVANCE(R13, 192, F8)
	ADVANCE(R14, 216, F9)
	ADVANCE(R15, 240, F10)
	ADVANCE(R16, 264, F11)
	ADVANCE(R17, 288, F12)
	ADVANCE(R19, 312, F13)
	ADVANCE(R20, 336, F14)
	ADVANCE(R21, 360, F15)
	SUBS $1, R25
	BEQ fallback
	CBNZ R4, level
	FSTPD (F0, F1), 0(R2)
	FSTPD (F2, F3), 16(R2)
	FSTPD (F4, F5), 32(R2)
	FSTPD (F6, F7), 48(R2)
	FSTPD (F8, F9), 64(R2)
	FSTPD (F10, F11), 80(R2)
	FSTPD (F12, F13), 96(R2)
	FSTPD (F14, F15), 112(R2)
	ADD $384, R1
	ADD $128, R2
	SUBS $16, R3
	BNE batch
	MOVD $1, R4
	MOVB R4, ret+32(FP)
	RET
fallback:
	MOVB ZR, ret+32(FP)
	RET
