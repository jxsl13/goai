//go:build !purego && !race

#include "textflag.h"
#include "go_asm.h"

// Each level begins at position (2^level - 1). The four path
// indices are relative to that level. Trees are consecutive.
// HI takes the right child for greater and unordered comparisons.
// The optional vote table has four rows of 64 eight-byte counters.
TEXT ·forestFour(SB), NOSPLIT, $0-48
	MOVD out+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD nodes+16(FP), R2
	MOVD count+24(FP), R3
	MOVD depth+32(FP), R4
	MOVD votes+40(FP), R23
	ADD $512, R23, R24
	ADD $512, R24, R25
	ADD $512, R25, R26
	MOVD (R1), R5
	MOVD 24(R1), R6
	MOVD 48(R1), R7
	MOVD 72(R1), R8
	FMOVD ZR, F0
	FMOVD ZR, F1
	FMOVD ZR, F2
	FMOVD ZR, F3
tree:
	MOVWU forestNode_feature(R2), R13
	FMOVD forestNode_value(R2), F4
	FMOVD (R5)(R13<<3), F8
	FMOVD (R6)(R13<<3), F9
	FMOVD (R7)(R13<<3), F10
	FMOVD (R8)(R13<<3), F11
	FCMPD F4, F8
	CSET HI, R9
	FCMPD F4, F9
	CSET HI, R10
	FCMPD F4, F10
	CSET HI, R11
	FCMPD F4, F11
	CSET HI, R12
	ADD $16, R2
	MOVD $32, R14
	SUBS $1, R4, R15
	BEQ leaf
level:
	ADD R9<<4, R2, R19
	ADD R10<<4, R2, R20
	ADD R11<<4, R2, R21
	ADD R12<<4, R2, R22
	MOVWU forestNode_feature(R19), R13
	FMOVD forestNode_value(R19), F4
	FMOVD (R5)(R13<<3), F8
	MOVWU forestNode_feature(R20), R13
	FMOVD forestNode_value(R20), F5
	FMOVD (R6)(R13<<3), F9
	MOVWU forestNode_feature(R21), R13
	FMOVD forestNode_value(R21), F6
	FMOVD (R7)(R13<<3), F10
	MOVWU forestNode_feature(R22), R13
	FMOVD forestNode_value(R22), F7
	FMOVD (R8)(R13<<3), F11
	FCMPD F4, F8
	CSET HI, R13
	ADD R9<<1, R13, R9
	FCMPD F5, F9
	CSET HI, R13
	ADD R10<<1, R13, R10
	FCMPD F6, F10
	CSET HI, R13
	ADD R11<<1, R13, R11
	FCMPD F7, F11
	CSET HI, R13
	ADD R12<<1, R13, R12
	ADD R14, R2
	LSL $1, R14
	SUBS $1, R15
	BNE level
leaf:
	ADD R9<<4, R2, R19
	ADD R10<<4, R2, R20
	ADD R11<<4, R2, R21
	ADD R12<<4, R2, R22
	FMOVD (R19), F4
	FMOVD (R20), F5
	FMOVD (R21), F6
	FMOVD (R22), F7
	CBNZ R23, vote
	FADDD F4, F0, F0
	FADDD F5, F1, F1
	FADDD F6, F2, F2
	FADDD F7, F3, F3
	B next
vote:
	FCVTZSD F4, R9
	FCVTZSD F5, R10
	FCVTZSD F6, R11
	FCVTZSD F7, R12
	MOVD (R23)(R9<<3), R19
	MOVD (R24)(R10<<3), R20
	MOVD (R25)(R11<<3), R21
	MOVD (R26)(R12<<3), R22
	ADD $1, R19
	MOVD R19, (R23)(R9<<3)
	ADD $1, R20
	MOVD R20, (R24)(R10<<3)
	ADD $1, R21
	MOVD R21, (R25)(R11<<3)
	ADD $1, R22
	MOVD R22, (R26)(R12<<3)
next:
	ADD R14, R2
	SUBS $1, R3
	BNE tree
	FSTPD (F0, F1), (R0)
	FSTPD (F2, F3), 16(R0)
	RET
