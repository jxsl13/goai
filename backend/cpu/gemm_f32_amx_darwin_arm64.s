//go:build !goexperiment.simd

#include "textflag.h"

// Pack contiguous groups of output rows or columns into F64 feature rows.
// width is 16 or 32 and features is positive.
TEXT ·packWidenedAMXRows(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	MOVD features+24(FP), R3
	MOVD stride+32(FP), R4
	LSR $3, R2, R2
	LSL $2, R4, R4

row_loop:
	MOVD R1, R5
	MOVD R2, R6
widen8:
	VLD1.P 32(R5), [V0.S4, V1.S4]
	VFCVTL V0.S2, V2.D2
	VFCVTL2 V0.S4, V3.D2
	VFCVTL V1.S2, V4.D2
	VFCVTL2 V1.S4, V5.D2
	VST1.P [V2.D2, V3.D2, V4.D2, V5.D2], 64(R0)
	SUBS $1, R6, R6
	BNE widen8
	ADD R4, R1, R1
	SUBS $1, R3, R3
	BNE row_loop
	RET

#define WIDEN_FEATURE(REG, DST) \
	VFCVTL REG.S2, V12.D2; \
	VFCVTL2 REG.S4, V13.D2; \
	VST1.P [V12.D2, V13.D2], 32(DST)

// Transpose a 4×4 block and widen each of the four feature rows before
// storing it. width is 16 or 32 and features is a positive multiple of four.
TEXT ·packWidenedAMXTranspose(SB), NOSPLIT, $0-40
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
	ADD R4, R6, R12
	ADD R4, R12, R13
	ADD R4, R13, R14
	VLD1 (R6), [V0.S4]
	VLD1 (R12), [V1.S4]
	VLD1 (R13), [V2.S4]
	VLD1 (R14), [V3.S4]
	VZIP1 V1.S4, V0.S4, V4.S4
	VZIP2 V1.S4, V0.S4, V5.S4
	VZIP1 V3.S4, V2.S4, V6.S4
	VZIP2 V3.S4, V2.S4, V7.S4
	VZIP1 V6.D2, V4.D2, V8.D2
	VZIP2 V6.D2, V4.D2, V9.D2
	VZIP1 V7.D2, V5.D2, V10.D2
	VZIP2 V7.D2, V5.D2, V11.D2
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

#define NARROW_AMX8 \
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]; \
	VFCVTN V0.D2, V4.S2; \
	VFCVTN2 V1.D2, V4.S4; \
	VFCVTN V2.D2, V5.S2; \
	VFCVTN2 V3.D2, V5.S4; \
	VST1.P [V4.S4, V5.S4], 32(R4)

// Write the 16×32 packed AMX result into the strided Float32 destination.
TEXT ·narrowAMXTileF32(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD stride+16(FP), R2
	LSL $2, R2, R2
	MOVD $16, R3
narrow_row:
	MOVD R0, R4
	NARROW_AMX8
	NARROW_AMX8
	NARROW_AMX8
	NARROW_AMX8
	ADD R2, R0, R0
	SUBS $1, R3, R3
	BNE narrow_row
	RET
