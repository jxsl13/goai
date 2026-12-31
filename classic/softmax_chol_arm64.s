//go:build !purego && !race

#include "textflag.h"

// Four rows share a transposed panel. Both count and width are
// positive multiples of four. Keep subtractions in pivot order.
TEXT ·newtonUpdate4(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD count+32(FP), R4
	MOVD width+40(FP), R5
	LSL $3, R3
	ADD R0, R3, R6
	ADD R6, R3, R7
	ADD R7, R3, R8
columns:
	VLD1 (R0), [V0.D2, V1.D2]
	VLD1 (R6), [V2.D2, V3.D2]
	VLD1 (R7), [V4.D2, V5.D2]
	VLD1 (R8), [V6.D2, V7.D2]
	MOVD R2, R9
	ADD R9, R3, R10
	ADD R10, R3, R11
	ADD R11, R3, R12
	MOVD R1, R13
	MOVD R4, R14
pivots:
	VLD1.P (R13)(R3), [V8.D2, V9.D2]
	VLD1R.P 8(R9), [V10.D2]
	VLD1R.P 8(R10), [V11.D2]
	VLD1R.P 8(R11), [V12.D2]
	VLD1R.P 8(R12), [V13.D2]
	VFMLS V10.D2, V8.D2, V0.D2
	VFMLS V10.D2, V9.D2, V1.D2
	VFMLS V11.D2, V8.D2, V2.D2
	VFMLS V11.D2, V9.D2, V3.D2
	VFMLS V12.D2, V8.D2, V4.D2
	VFMLS V12.D2, V9.D2, V5.D2
	VFMLS V13.D2, V8.D2, V6.D2
	VFMLS V13.D2, V9.D2, V7.D2
	SUBS $1, R14
	BNE pivots
	VST1.P [V0.D2, V1.D2], 32(R0)
	VST1.P [V2.D2, V3.D2], 32(R6)
	VST1.P [V4.D2, V5.D2], 32(R7)
	VST1.P [V6.D2, V7.D2], 32(R8)
	ADD $32, R1
	SUBS $4, R5
	BNE columns
	RET
