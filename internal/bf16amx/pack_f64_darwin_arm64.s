#include "textflag.h"

// Transpose four source rows and four features at a time into a feature-major
// AMX panel. Both counts are positive multiples of four.
TEXT ·TransposeBlockF64(SB), NOSPLIT, $0-48
	MOVD dstStride+40(FP), R10
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	MOVD features+24(FP), R3
	MOVD stride+32(FP), R4
	LSL $3, R4, R4
	LSL $3, R10, R10

row_group:
	MOVD R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
	ADD R4, R8, R1
	MOVD R0, R9
	MOVD R3, R11

feature_group:
	VLD1.P 32(R5), [V0.D2, V1.D2]
	VLD1.P 32(R6), [V2.D2, V3.D2]
	VLD1.P 32(R7), [V4.D2, V5.D2]
	VLD1.P 32(R8), [V6.D2, V7.D2]
	VZIP1 V2.D2, V0.D2, V8.D2
	VZIP1 V6.D2, V4.D2, V9.D2
	VZIP2 V2.D2, V0.D2, V10.D2
	VZIP2 V6.D2, V4.D2, V11.D2
	VZIP1 V3.D2, V1.D2, V12.D2
	VZIP1 V7.D2, V5.D2, V13.D2
	VZIP2 V3.D2, V1.D2, V14.D2
	VZIP2 V7.D2, V5.D2, V15.D2
	VST1 [V8.D2, V9.D2], (R9)
	ADD R10, R9, R9
	VST1 [V10.D2, V11.D2], (R9)
	ADD R10, R9, R9
	VST1 [V12.D2, V13.D2], (R9)
	ADD R10, R9, R9
	VST1 [V14.D2, V15.D2], (R9)
	ADD R10, R9, R9
	SUBS $4, R11, R11
	BNE feature_group
	ADD $32, R0, R0
	SUBS $4, R2, R2
	BNE row_group
	RET
