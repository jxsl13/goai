//go:build !purego && !race

#include "textflag.h"

// Both rows start with the same coordinate. Consume the smaller
// subsequent key, advancing both cursors on equality.
#define STEP \
	MOVD (R0)(R6<<3), R8; \
	MOVD (R1)(R7<<3), R9; \
	FMOVD (R2)(R6<<3), F1; \
	FMOVD (R3)(R7<<3), F2; \
	CMP R9, R8; \
	FCSELD LS, F1, F31, F1; \
	FCSELD HS, F2, F31, F2; \
	CINC LS, R6, R6; \
	CINC HS, R7, R7; \
	FSUBD F2, F1, F1

#define L1 \
	FABSD F1, F1; \
	FADDD F1, F0, F0
#define L2 FMADDD F1, F0, F1, F0

TEXT ·knnShortMerge(SB), NOSPLIT, $0-64
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD x+16(FP), R2
	MOVD y+24(FP), R3
	MOVD n+32(FP), R4
	MOVD m+40(FP), R5
	MOVBU l1+48(FP), R10
	MOVD $1, R6
	MOVD $1, R7
	FMOVD ZR, F31
	FMOVD (R2), F1
	FMOVD (R3), F2
	FSUBD F2, F1, F1
	CBNZ R10, abs
	FMULD F1, F1, F0
check:
	CMP R4, R6
	BGE ytail
	CMP R5, R7
	BGE xtail
	STEP
	L2
	B check
xtail:
	FMOVD (R2)(R6<<3), F1
	ADD $1, R6
	L2
	CMP R4, R6
	BLT xtail
	B done
ytail:
	CMP R5, R7
	BGE done
	FMOVD (R3)(R7<<3), F1
	ADD $1, R7
	L2
	B ytail
abs:
	FABSD F1, F0
checkabs:
	CMP R4, R6
	BGE yabs
	CMP R5, R7
	BGE xabs
	STEP
	L1
	B checkabs
xabs:
	FMOVD (R2)(R6<<3), F1
	ADD $1, R6
	L1
	CMP R4, R6
	BLT xabs
	B done
yabs:
	CMP R5, R7
	BGE done
	FMOVD (R3)(R7<<3), F1
	ADD $1, R7
	L1
	B yabs
done:
	FMOVD F0, ret+56(FP)
	RET
