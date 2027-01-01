//go:build !purego && !race

#include "textflag.h"

// Select the smaller unsigned key. Equal keys consume both entries.
// A training sentinel (-1) is larger than every padded query key (-2).
#define MERGE(A, B, SUM) \
	MOVD (A), R24; \
	MOVD (B), R25; \
	FMOVD 8(A), F16; \
	FMOVD 8(B), F17; \
	CMP R25, R24; \
	FCSELD LS, F16, F31, F16; \
	FCSELD HS, F17, F31, F17; \
	ADD $16, A, R26; \
	CSEL LS, R26, A, A; \
	ADD $16, B, R26; \
	CSEL HS, R26, B, B; \
	FSUBD F17, F16, F18; \
	FMADDD F18, SUM, F18, SUM

TEXT ·svcMergeDots(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD train+8(FP), R1
	MOVD q+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD steps+32(FP), R4
	MOVD groups+40(FP), R5
	LSL $4, R3
	FMOVD ZR, F31
batch:
	MOVD R1, R7
	ADD R3, R7, R8
	ADD R3, R8, R9
	ADD R3, R9, R10
	ADD R3, R10, R11
	ADD R3, R11, R12
	ADD R3, R12, R13
	ADD R3, R13, R14
	ADD R3, R14, R1
	MOVD R2, R15
	FMOVD ZR, F0
	MOVD R2, R16
	FMOVD ZR, F1
	MOVD R2, R17
	FMOVD ZR, F2
	MOVD R2, R19
	FMOVD ZR, F3
	MOVD R2, R20
	FMOVD ZR, F4
	MOVD R2, R21
	FMOVD ZR, F5
	MOVD R2, R22
	FMOVD ZR, F6
	MOVD R2, R23
	FMOVD ZR, F7
	MOVD R4, R6
step:
	MERGE(R7, R15, F0)
	MERGE(R8, R16, F1)
	MERGE(R9, R17, F2)
	MERGE(R10, R19, F3)
	MERGE(R11, R20, F4)
	MERGE(R12, R21, F5)
	MERGE(R13, R22, F6)
	MERGE(R14, R23, F7)
	SUBS $1, R6
	BNE step
	FSTPD (F0, F1), 0(R0)
	FSTPD (F2, F3), 16(R0)
	FSTPD (F4, F5), 32(R0)
	FSTPD (F6, F7), 48(R0)
	ADD $64, R0
	SUBS $1, R5
	BNE batch
	RET
