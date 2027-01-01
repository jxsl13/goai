#include "textflag.h"

#define WIDEN_FEATURE(REG, DST) \
	VFCVTL REG.S2, V12.D2; \
	VFCVTL2 REG.S4, V13.D2; \
	VST1.P [V12.D2, V13.D2], 32(DST)

// Load four strided FP32 rows and transpose them into V8..V11.
#define TRANSPOSE_4X4() \
	ADD R4, R6, R12; \
	ADD R4, R12, R13; \
	ADD R4, R13, R14; \
	VLD1 (R6), [V0.S4]; \
	VLD1 (R12), [V1.S4]; \
	VLD1 (R13), [V2.S4]; \
	VLD1 (R14), [V3.S4]; \
	VZIP1 V1.S4, V0.S4, V4.S4; \
	VZIP2 V1.S4, V0.S4, V5.S4; \
	VZIP1 V3.S4, V2.S4, V6.S4; \
	VZIP2 V3.S4, V2.S4, V7.S4; \
	VZIP1 V6.D2, V4.D2, V8.D2; \
	VZIP2 V6.D2, V4.D2, V9.D2; \
	VZIP1 V7.D2, V5.D2, V10.D2; \
	VZIP2 V7.D2, V5.D2, V11.D2

// Transpose a 4×4 block and widen each of the four feature rows before
// storing it. width is 16 or 32 and features is a positive multiple of four.
TEXT ·PackTransposeF32(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	MOVD features+24(FP), R3
	MOVD stride+32(FP), R4
	LSL $3, R2, R5
	LSR $2, R2, R2
	LSR $2, R3, R3
	LSL $2, R4, R4
	LSL $2, R4, R17

features4:
	MOVD R1, R6
	MOVD R2, R7
	MOVD R0, R8
	ADD R5, R8, R9
	ADD R5, R9, R10
	ADD R5, R10, R11
rows4:
	TRANSPOSE_4X4()
	WIDEN_FEATURE(V8, R8)
	WIDEN_FEATURE(V9, R9)
	WIDEN_FEATURE(V10, R10)
	WIDEN_FEATURE(V11, R11)
	ADD R17, R6, R6
	SUBS $1, R7, R7
	BNE rows4
	ADD $16, R1, R1
	ADD R5<<2, R0, R0
	SUBS $1, R3, R3
	BNE features4
	RET

// Keep the transposed values in FP32 for 32-column AMX panels.
TEXT ·transposePanel(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	MOVD features+24(FP), R3
	MOVD stride+32(FP), R4
	LSL $2, R2, R5
	LSR $2, R2, R2
	LSR $2, R3, R3
	LSL $2, R4, R4
	LSL $2, R4, R17

features4:
	MOVD R1, R6
	MOVD R2, R7
	MOVD R0, R8
	ADD R5, R8, R9
	ADD R5, R9, R10
	ADD R5, R10, R11
rows4:
	TRANSPOSE_4X4()
	VST1.P [V8.S4], 16(R8)
	VST1.P [V9.S4], 16(R9)
	VST1.P [V10.S4], 16(R10)
	VST1.P [V11.S4], 16(R11)
	ADD R17, R6, R6
	SUBS $1, R7, R7
	BNE rows4
	ADD $16, R1, R1
	ADD R5<<2, R0, R0
	SUBS $1, R3, R3
	BNE features4
	RET
