//go:build !purego

#include "textflag.h"

// Project eight feature columns in ascending sample order.
TEXT ·pcaProject8(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD data+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD n+24(FP), R3
	MOVD d+32(FP), R4
	MOVD groups+40(FP), R5
	LSL $3, R4
project:
	MOVD R1, R6
	MOVD R2, R7
	MOVD R3, R8
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
sample:
	VLD1.P (R6)(R4), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1R.P 8(R7), [V8.D2]
	VFMLA V8.D2, V4.D2, V0.D2
	VFMLA V8.D2, V5.D2, V1.D2
	VFMLA V8.D2, V6.D2, V2.D2
	VFMLA V8.D2, V7.D2, V3.D2
	SUBS $1, R8
	BNE sample
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	ADD $64, R1
	SUBS $1, R5
	BNE project
	RET

// Four sample rows against four sample rows. Load two features per
// iteration and accumulate both in order. The caller handles an odd tail.
// FMLA Vdst.2D, Vsrc.2D, Vweight.D[lane]
#define LANE_MADD(dst,src,weight,lane) WORD $(0x4fc01000 | (weight<<16) | (lane<<11) | (src<<5) | dst)

TEXT ·pcaGram4(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R5
	MOVD d+24(FP), R9
	MOVD stride+32(FP), R10
	LSL $3, R10
	ADD R9<<3, R1, R2
	ADD R9<<3, R2, R3
	ADD R9<<3, R3, R4
	ADD R9<<3, R5, R6
	ADD R9<<3, R6, R7
	ADD R9<<3, R7, R8
	LSR $1, R9
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
featurePair:
	VLD1.P 16(R5), [V12.D2]
	VLD1.P 16(R6), [V13.D2]
	VLD1.P 16(R7), [V14.D2]
	VLD1.P 16(R8), [V15.D2]
	VLD1.P 16(R1), [V8.D2]
	VLD1.P 16(R2), [V9.D2]
	VLD1.P 16(R3), [V10.D2]
	VLD1.P 16(R4), [V11.D2]
	VZIP1 V13.D2, V12.D2, V16.D2
	VZIP1 V15.D2, V14.D2, V17.D2
	VZIP2 V13.D2, V12.D2, V18.D2
	VZIP2 V15.D2, V14.D2, V19.D2
	LANE_MADD(0,16,8,0)
	LANE_MADD(1,17,8,0)
	LANE_MADD(2,16,9,0)
	LANE_MADD(3,17,9,0)
	LANE_MADD(4,16,10,0)
	LANE_MADD(5,17,10,0)
	LANE_MADD(6,16,11,0)
	LANE_MADD(7,17,11,0)
	LANE_MADD(0,18,8,1)
	LANE_MADD(1,19,8,1)
	LANE_MADD(2,18,9,1)
	LANE_MADD(3,19,9,1)
	LANE_MADD(4,18,10,1)
	LANE_MADD(5,19,10,1)
	LANE_MADD(6,18,11,1)
	LANE_MADD(7,19,11,1)
	SUBS $1, R9
	BNE featurePair
	VST1.P [V0.D2, V1.D2], (R0)(R10)
	VST1.P [V2.D2, V3.D2], (R0)(R10)
	VST1.P [V4.D2, V5.D2], (R0)(R10)
	VST1 [V6.D2, V7.D2], (R0)
	RET
