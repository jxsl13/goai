//go:build !purego && !race

#include "textflag.h"

// Visit observations in order. Canonical CSR has strictly increasing
// columns within each row, so four read-modify-writes are independent.
// The assignment step has already produced valid cluster indices.
TEXT ·lloydCSRAdd(SB), NOSPLIT, $0-72
	MOVD sums+0(FP), R0
	MOVD counts+8(FP), R1
	MOVD labels+16(FP), R2
	MOVD changed+24(FP), R3
	MOVD offsets+32(FP), R4
	MOVD cols+40(FP), R5
	MOVD values+48(FP), R6
	MOVD n+56(FP), R7
	MOVD d+64(FP), R8
	LSL $3, R8
	MOVD ZR, R9
row:
	MOVD (R2)(R9<<3), R10
	MOVBU (R3)(R10), R11
	CBZ R11, next
	MOVD (R1)(R10<<3), R11
	ADD $1, R11
	MOVD R11, (R1)(R10<<3)
	MADD R10, R0, R8, R12
	ADD R9<<3, R4, R11
	LDP (R11), (R13, R15)
	SUB R13, R15, R15
	ADD R13<<3, R6, R14
	ADD R13<<3, R5, R13
	CMP $4, R15
	BLT tail
four:
	LDP (R13), (R16, R17)
	LDP 16(R13), (R19, R20)
	FLDPD (R14), (F0, F1)
	FLDPD 16(R14), (F2, F3)
	FMOVD (R12)(R16<<3), F4
	FMOVD (R12)(R17<<3), F5
	FMOVD (R12)(R19<<3), F6
	FMOVD (R12)(R20<<3), F7
	FADDD F0, F4, F4
	FADDD F1, F5, F5
	FADDD F2, F6, F6
	FADDD F3, F7, F7
	FMOVD F4, (R12)(R16<<3)
	FMOVD F5, (R12)(R17<<3)
	FMOVD F6, (R12)(R19<<3)
	FMOVD F7, (R12)(R20<<3)
	ADD $32, R13
	ADD $32, R14
	SUB $4, R15
	CMP $4, R15
	BGE four
tail:
	CBZ R15, next
one:
	MOVD.P 8(R13), R16
	FMOVD.P 8(R14), F0
	FMOVD (R12)(R16<<3), F4
	FADDD F0, F4, F4
	FMOVD F4, (R12)(R16<<3)
	SUBS $1, R15
	BNE one
next:
	ADD $1, R9
	CMP R7, R9
	BLT row
	RET
