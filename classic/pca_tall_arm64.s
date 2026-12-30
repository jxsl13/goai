//go:build !purego

#include "textflag.h"

// Four centered observations, applied in order. The temporary covariance
// stride is padded to four columns. Only the lower triangle is retained.
TEXT ·pcaAccumulate4(SB), NOSPLIT, $0-64
	MOVD data+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD e+32(FP), R4
	MOVD stride+40(FP), R5
	MOVD first+48(FP), R6
	MOVD last+56(FP), R7
	ADD R6<<3, R1, R8
	ADD R6<<3, R2, R9
	ADD R6<<3, R3, R10
	ADD R6<<3, R4, R11
row:
	VLD1R.P 8(R8), [V0.D2]
	VLD1R.P 8(R9), [V1.D2]
	VLD1R.P 8(R10), [V2.D2]
	VLD1R.P 8(R11), [V3.D2]
	MOVD R1, R12
	MOVD R2, R13
	MOVD R3, R14
	MOVD R4, R15
	MOVD R0, R16
	MOVD R6, R17
col:
	VLD1 (R16), [V4.D2, V5.D2]
	VLD1.P 32(R12), [V6.D2, V7.D2]
	VLD1.P 32(R13), [V8.D2, V9.D2]
	VLD1.P 32(R14), [V10.D2, V11.D2]
	VLD1.P 32(R15), [V12.D2, V13.D2]
	VFMLA V0.D2, V6.D2, V4.D2
	VFMLA V0.D2, V7.D2, V5.D2
	VFMLA V1.D2, V8.D2, V4.D2
	VFMLA V1.D2, V9.D2, V5.D2
	VFMLA V2.D2, V10.D2, V4.D2
	VFMLA V2.D2, V11.D2, V5.D2
	VFMLA V3.D2, V12.D2, V4.D2
	VFMLA V3.D2, V13.D2, V5.D2
	VST1.P [V4.D2, V5.D2], 32(R16)
	SUBS $4, R17
	BGE col
	ADD R5<<3, R0
	ADD $1, R6
	CMP R7, R6
	BLT row
	RET
