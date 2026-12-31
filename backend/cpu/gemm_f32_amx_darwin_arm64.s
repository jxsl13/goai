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

#define NARROW_AMX8 \
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]; \
	VFCVTN V0.D2, V4.S2; \
	VFCVTN2 V1.D2, V4.S4; \
	VFCVTN V2.D2, V5.S2; \
	VFCVTN2 V3.D2, V5.S4; \
	VST1.P [V4.S4, V5.S4], 32(R4)

// Write the active rows of the 16×32 packed AMX result into the strided Float32 destination.
TEXT ·narrowAMXTileF32(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD stride+16(FP), R2
	LSL $2, R2, R2
	MOVD rows+24(FP), R3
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
