//go:build !purego && !race

#include "textflag.h"
#include "go_asm.h"

// All features have been validated by Predict. Scratch entries are
// (node index, output index) pairs. The output index selects either
// the tree in a forest or the query row for a single tree.
TEXT ·forestWalk(SB), NOSPLIT, $0-64
	MOVD nodes+0(FP), R0
	MOVD roots+8(FP), R1
	MOVD row+16(FP), R2
	MOVD out+24(FP), R3
	MOVD n+32(FP), R4
	MOVD scratch+40(FP), R5
	MOVD R5, R6
	MOVD ZR, R7
	CBZ R1, initRows
	MOVD R2, R17
	MOVD R2, R24
	MOVD R2, R25
	MOVD R2, R26
init:
	MOVD.P 8(R1), R8
	STP.P (R8, R7), 16(R6)
	ADD $1, R7, R7
	CMP R4, R7
	BLT init
	MOVD ZR, R1
	B level
initRows:
	MOVD rows+48(FP), R1
	MOVD root+56(FP), R8
repeat:
	STP.P (R8, R7), 16(R6)
	ADD $1, R7, R7
	CMP R4, R7
	BLT repeat
// R6 marks the end of the current list. R7 reads it and R8 counts
// the next list. Read a group before compacting it into the same space.
level:
	MOVD R5, R7
	MOVD ZR, R8
	ADD $64, R5, R4
	CMP R6, R4
	BGT tail
four:
	LDP 0(R7), (R9, R10)
	LDP 16(R7), (R11, R12)
	LDP 32(R7), (R13, R14)
	LDP 48(R7), (R15, R16)
	ADD R9<<4, R0, R19
	ADD R11<<4, R0, R20
	ADD R13<<4, R0, R21
	ADD R15<<4, R0, R22
	// R1 is zero for a shared row. Otherwise index 24-byte slice
	// headers to load the four independent feature vectors.
	CBZ R1, features
	ADD R10<<1, R10, R17
	MOVD (R1)(R17<<3), R17
	ADD R12<<1, R12, R24
	MOVD (R1)(R24<<3), R24
	ADD R14<<1, R14, R25
	MOVD (R1)(R25<<3), R25
	ADD R16<<1, R16, R26
	MOVD (R1)(R26<<3), R26
features:
	MOVWU forestNode_feature(R19), R23
	FMOVD forestNode_value(R19), F0
	MOVWU forestNode_left(R19), R19
	FMOVD (R17)(R23<<3), F4
	MOVWU forestNode_feature(R20), R23
	FMOVD forestNode_value(R20), F1
	MOVWU forestNode_left(R20), R20
	FMOVD (R24)(R23<<3), F5
	MOVWU forestNode_feature(R21), R23
	FMOVD forestNode_value(R21), F2
	MOVWU forestNode_left(R21), R21
	FMOVD (R25)(R23<<3), F6
	MOVWU forestNode_feature(R22), R23
	FMOVD forestNode_value(R22), F3
	MOVWU forestNode_left(R22), R22
	FMOVD (R26)(R23<<3), F7
	// Each later level overwrites the threshold until the leaf value
	// is reached. HI selects the right child on greater or unordered.
	FMOVD F0, (R3)(R10<<3)
	ADD R19, R9, R9
	FCMPD F0, F4
	CINC HI, R9, R9
	FMOVD F1, (R3)(R12<<3)
	ADD R20, R11, R11
	FCMPD F1, F5
	CINC HI, R11, R11
	FMOVD F2, (R3)(R14<<3)
	ADD R21, R13, R13
	FCMPD F2, F6
	CINC HI, R13, R13
	FMOVD F3, (R3)(R16<<3)
	ADD R22, R15, R15
	FCMPD F3, F7
	CINC HI, R15, R15
	// Keep only nonzero child offsets. Finished slots are reused.
	ADD R8<<4, R5, R23
	CMP $0, R19
	CINC NE, R8, R8
	STP (R9, R10), (R23)
	ADD R8<<4, R5, R23
	CMP $0, R20
	CINC NE, R8, R8
	STP (R11, R12), (R23)
	ADD R8<<4, R5, R23
	CMP $0, R21
	CINC NE, R8, R8
	STP (R13, R14), (R23)
	ADD R8<<4, R5, R23
	CMP $0, R22
	CINC NE, R8, R8
	STP (R15, R16), (R23)
	ADD $64, R7, R7
	ADD $64, R7, R4
	CMP R6, R4
	BLE four
	CMP R6, R7
	BEQ done
tail:
	LDP.P 16(R7), (R9, R10)
	ADD R9<<4, R0, R11
	MOVWU forestNode_feature(R11), R12
	MOVWU forestNode_left(R11), R13
	FMOVD forestNode_value(R11), F0
	CBZ R1, last
	ADD R10<<1, R10, R17
	MOVD (R1)(R17<<3), R17
last:
	FMOVD (R17)(R12<<3), F1
	FMOVD F0, (R3)(R10<<3)
	ADD R13, R9, R14
	FCMPD F0, F1
	CINC HI, R14, R14
	ADD R8<<4, R5, R23
	CMP $0, R13
	CINC NE, R8, R8
	STP (R14, R10), (R23)
	CMP R6, R7
	BLT tail
done:
	ADD R8<<4, R5, R6
	CBNZ R8, level
	RET
