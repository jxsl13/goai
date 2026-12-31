//go:build !purego && !race

#include "textflag.h"
#include "go_asm.h"

// Each validated row follows three splits per tree. HI after the
// floating comparison means greater or unordered, matching !(x <= t).
TEXT ·gbmScore4(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD trees+16(FP), R2
	MOVD count+24(FP), R3
	FMOVD base+32(FP), F0
	FMOVD rate+40(FP), F4
	FMOVD F0, F1
	FMOVD F0, F2
	FMOVD F0, F3
	MOVD (R1), R5
	MOVD 24(R1), R6
	MOVD 48(R1), R7
	MOVD 72(R1), R8
tree:
	MOVD gbmShallow_features(R2), R4
	FMOVD gbmShallow_thresholds(R2), F5
	FMOVD (R5)(R4<<3), F6
	FMOVD (R6)(R4<<3), F7
	FMOVD (R7)(R4<<3), F8
	FMOVD (R8)(R4<<3), F9
	FCMPD F5, F6
	CSET HI, R9
	FCMPD F5, F7
	CSET HI, R10
	FCMPD F5, F8
	CSET HI, R11
	FCMPD F5, F9
	CSET HI, R12
	ADD $(gbmShallow_features+8), R2, R13
	ADD $(gbmShallow_thresholds+8), R2, R14
	MOVD (R13)(R9<<3), R19
	FMOVD (R14)(R9<<3), F10
	MOVD (R13)(R10<<3), R20
	FMOVD (R14)(R10<<3), F11
	MOVD (R13)(R11<<3), R21
	FMOVD (R14)(R11<<3), F12
	MOVD (R13)(R12<<3), R22
	FMOVD (R14)(R12<<3), F13
	FMOVD (R5)(R19<<3), F6
	FMOVD (R6)(R20<<3), F7
	FMOVD (R7)(R21<<3), F8
	FMOVD (R8)(R22<<3), F9
	FCMPD F10, F6
	CSET HI, R19
	ADD R9<<1, R19, R9
	FCMPD F11, F7
	CSET HI, R20
	ADD R10<<1, R20, R10
	FCMPD F12, F8
	CSET HI, R21
	ADD R11<<1, R21, R11
	FCMPD F13, F9
	CSET HI, R22
	ADD R12<<1, R22, R12
	ADD $(gbmShallow_features+24), R2, R13
	ADD $(gbmShallow_thresholds+24), R2, R14
	MOVD (R13)(R9<<3), R19
	FMOVD (R14)(R9<<3), F10
	MOVD (R13)(R10<<3), R20
	FMOVD (R14)(R10<<3), F11
	MOVD (R13)(R11<<3), R21
	FMOVD (R14)(R11<<3), F12
	MOVD (R13)(R12<<3), R22
	FMOVD (R14)(R12<<3), F13
	FMOVD (R5)(R19<<3), F6
	FMOVD (R6)(R20<<3), F7
	FMOVD (R7)(R21<<3), F8
	FMOVD (R8)(R22<<3), F9
	FCMPD F10, F6
	CSET HI, R19
	ADD R9<<1, R19, R9
	FCMPD F11, F7
	CSET HI, R20
	ADD R10<<1, R20, R10
	FCMPD F12, F8
	CSET HI, R21
	ADD R11<<1, R21, R11
	FCMPD F13, F9
	CSET HI, R22
	ADD R12<<1, R22, R12
	ADD $gbmShallow_leaves, R2, R13
	FMOVD (R13)(R9<<3), F6
	FMOVD (R13)(R10<<3), F7
	FMOVD (R13)(R11<<3), F8
	FMOVD (R13)(R12<<3), F9
	FMADDD F4, F0, F6, F0
	FMADDD F4, F1, F7, F1
	FMADDD F4, F2, F8, F2
	FMADDD F4, F3, F9, F3
	ADD $gbmShallow__size, R2, R2
	SUBS $1, R3
	BNE tree
	FMOVD F0, 0(R0)
	FMOVD F1, 8(R0)
	FMOVD F2, 16(R0)
	FMOVD F3, 24(R0)
	RET
