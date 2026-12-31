//go:build !purego && !race

#include "textflag.h"

// Four observations share the packed output. For each feature a,
// round w*x[a] first and then accumulate the products in sample order.
TEXT ·weightedGramNEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD stride+16(FP), R5
	MOVD first+24(FP), R6
	MOVD last+32(FP), R7
	MOVD w+40(FP), R8
	ADD R5<<3, R1, R2
	ADD R5<<3, R2, R3
	ADD R5<<3, R3, R4
	VLD1R.P 8(R8), [V16.D2]
	VLD1R.P 8(R8), [V17.D2]
	VLD1R.P 8(R8), [V18.D2]
	VLD1R (R8), [V19.D2]
	ADD R6<<3, R1, R8
	ADD R6<<3, R2, R9
	ADD R6<<3, R3, R10
	ADD R6<<3, R4, R11
feature:
	VLD1R.P 8(R8), [V0.D2]
	VLD1R.P 8(R9), [V1.D2]
	VLD1R.P 8(R10), [V2.D2]
	VLD1R.P 8(R11), [V3.D2]
	VFMUL V16.D2, V0.D2, V0.D2
	VFMUL V17.D2, V1.D2, V1.D2
	VFMUL V18.D2, V2.D2, V2.D2
	VFMUL V19.D2, V3.D2, V3.D2
	BIC $3, R6, R16
	ADD R16<<3, R1, R12
	ADD R16<<3, R2, R13
	ADD R16<<3, R3, R14
	ADD R16<<3, R4, R15
	SUB R16, R5, R16
columns:
	VLD1 (R0), [V4.D2, V5.D2]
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
	VST1.P [V4.D2, V5.D2], 32(R0)
	SUBS $4, R16
	BNE columns
	ADD $1, R6
	CMP R7, R6
	BLT feature
	RET
// FMLA Vout.2D, Vdata.2D, Vcoeff.D[lane].
#define GRAM_FMLA(out, data, coeff, lane) WORD $(0x4fc01000 | (coeff)<<16 | (data)<<5 | (out) | (lane)<<11)

// For each group of four packed rows, keep up to 32 sums in registers
// across count samples. first and last are multiples of four.
TEXT ·gramPanelNEON(SB), NOSPLIT, $0-56
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD count+32(FP), R4
	MOVD first+40(FP), R5
	MOVD last+48(FP), R6
	LSL $3, R3, R7
gramRows:
	SUB R5, R3, R8
	ADD R8<<3, R0, R9
	ADD R8<<3, R9, R10
	ADD R8<<3, R10, R11
	ADD R5<<3, R1, R12
	MOVD R12, R13
gramCols:
	CMP $8, R8
	BLT gramTail
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R9), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1 (R10), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1 (R11), [V12.D2, V13.D2, V14.D2, V15.D2]
	MOVD R4, R14
	MOVD R2, R15
	MOVD R12, R16
	MOVD R13, R17
gramWide:
	VLD1 (R17), [V16.D2, V17.D2, V18.D2, V19.D2]
	VLD1R.P 8(R15), [V20.D2]
	VLD1 (R16), [V21.D2, V22.D2]
	VFMUL V20.D2, V21.D2, V21.D2
	VFMUL V20.D2, V22.D2, V22.D2
	GRAM_FMLA(0, 16, 21, 0)
	GRAM_FMLA(1, 17, 21, 0)
	GRAM_FMLA(2, 18, 21, 0)
	GRAM_FMLA(3, 19, 21, 0)
	GRAM_FMLA(4, 16, 21, 1)
	GRAM_FMLA(5, 17, 21, 1)
	GRAM_FMLA(6, 18, 21, 1)
	GRAM_FMLA(7, 19, 21, 1)
	GRAM_FMLA(8, 16, 22, 0)
	GRAM_FMLA(9, 17, 22, 0)
	GRAM_FMLA(10, 18, 22, 0)
	GRAM_FMLA(11, 19, 22, 0)
	GRAM_FMLA(12, 16, 22, 1)
	GRAM_FMLA(13, 17, 22, 1)
	GRAM_FMLA(14, 18, 22, 1)
	GRAM_FMLA(15, 19, 22, 1)
	ADD R7, R16
	ADD R7, R17
	SUBS $1, R14
	BNE gramWide
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R9)
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R10)
	VST1.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R11)
	ADD $64, R13
	SUBS $8, R8
	BNE gramCols
	B gramNext
gramTail:
	VLD1 (R0), [V0.D2, V1.D2]
	VLD1 (R9), [V4.D2, V5.D2]
	VLD1 (R10), [V8.D2, V9.D2]
	VLD1 (R11), [V12.D2, V13.D2]
	MOVD R4, R14
	MOVD R2, R15
	MOVD R12, R16
	MOVD R13, R17
gramNarrow:
	VLD1 (R17), [V16.D2, V17.D2]
	VLD1R.P 8(R15), [V20.D2]
	VLD1 (R16), [V21.D2, V22.D2]
	VFMUL V20.D2, V21.D2, V21.D2
	VFMUL V20.D2, V22.D2, V22.D2
	GRAM_FMLA(0, 16, 21, 0)
	GRAM_FMLA(1, 17, 21, 0)
	GRAM_FMLA(4, 16, 21, 1)
	GRAM_FMLA(5, 17, 21, 1)
	GRAM_FMLA(8, 16, 22, 0)
	GRAM_FMLA(9, 17, 22, 0)
	GRAM_FMLA(12, 16, 22, 1)
	GRAM_FMLA(13, 17, 22, 1)
	ADD R7, R16
	ADD R7, R17
	SUBS $1, R14
	BNE gramNarrow
	VST1.P [V0.D2, V1.D2], 32(R0)
	VST1.P [V4.D2, V5.D2], 32(R9)
	VST1.P [V8.D2, V9.D2], 32(R10)
	VST1.P [V12.D2, V13.D2], 32(R11)
gramNext:
	MOVD R11, R0
	ADD $4, R5
	CMP R6, R5
	BLT gramRows
	RET
