//go:build !purego && !race

#include "textflag.h"

// x and resp contain validated slice headers. Apply one responsibility
// to four adjacent features, iterating the rows in their original order.
TEXT ·gmmMomentRows(SB), NOSPLIT, $0-64
	MOVD dst+0(FP), R0
	MOVD mean+8(FP), R1
	MOVD x+16(FP), R2
	MOVD resp+24(FP), R3
	MOVD n+32(FP), R4
	MOVD d+40(FP), R5
	MOVD c+48(FP), R6
	FMOVD ZR, F16
	// Amortize each sum load over four rows, keeping the additions
	// in observation order. Unaligned widths use the tail loop.
	CBNZ R1, varianceCheck
	TST $7, R5
	BNE row
	CMP $4, R4
	BLT row
group:
	MOVD.P 24(R2), R7
	MOVD.P 24(R3), R11
	ADD R6<<3, R11
	VLD1R (R11), [V20.D2]
	MOVD.P 24(R2), R8
	MOVD.P 24(R3), R11
	ADD R6<<3, R11
	VLD1R (R11), [V21.D2]
	MOVD.P 24(R2), R9
	MOVD.P 24(R3), R11
	ADD R6<<3, R11
	VLD1R (R11), [V22.D2]
	MOVD.P 24(R2), R10
	MOVD.P 24(R3), R11
	ADD R6<<3, R11
	VLD1R (R11), [V23.D2]
	FADDD F20, F16, F16
	FADDD F21, F16, F16
	FADDD F22, F16, F16
	FADDD F23, F16, F16
	MOVD R0, R11
	MOVD R5, R12
features:
	VLD1 (R11), [V24.D2, V25.D2, V26.D2, V27.D2]
	VLD1.P 64(R7), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R8), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1.P 64(R9), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1.P 64(R10), [V12.D2, V13.D2, V14.D2, V15.D2]
	VFMLA V20.D2, V0.D2, V24.D2
	VFMLA V20.D2, V1.D2, V25.D2
	VFMLA V20.D2, V2.D2, V26.D2
	VFMLA V20.D2, V3.D2, V27.D2
	VFMLA V21.D2, V4.D2, V24.D2
	VFMLA V21.D2, V5.D2, V25.D2
	VFMLA V21.D2, V6.D2, V26.D2
	VFMLA V21.D2, V7.D2, V27.D2
	VFMLA V22.D2, V8.D2, V24.D2
	VFMLA V22.D2, V9.D2, V25.D2
	VFMLA V22.D2, V10.D2, V26.D2
	VFMLA V22.D2, V11.D2, V27.D2
	VFMLA V23.D2, V12.D2, V24.D2
	VFMLA V23.D2, V13.D2, V25.D2
	VFMLA V23.D2, V14.D2, V26.D2
	VFMLA V23.D2, V15.D2, V27.D2
	VST1.P [V24.D2, V25.D2, V26.D2, V27.D2], 64(R11)
	SUBS $8, R12
	BNE features
	SUB $4, R4
	CMP $4, R4
	BGE group
	CBZ R4, done
	B row

// For aligned widths, share the mean and variance accumulators across
// two observations. Round each weighted difference before multiplying.
varianceCheck:
	TST $7, R5
	BNE row
	CMP $2, R4
	BLT row
variancePair:
	MOVD.P 24(R2), R7
	MOVD.P 24(R2), R8
	MOVD.P 24(R3), R9
	MOVD.P 24(R3), R10
	ADD R6<<3, R9
	ADD R6<<3, R10
	VLD1R (R9), [V25.D2]
	VLD1R (R10), [V26.D2]
	MOVD R0, R9
	MOVD R1, R11
	MOVD R5, R10
varianceFeatures:
	VLD1.P 64(R7), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R8), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1.P 64(R11), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1 (R9), [V12.D2, V13.D2, V14.D2, V15.D2]
	VFSUB V8.D2, V0.D2, V0.D2
	VFSUB V9.D2, V1.D2, V1.D2
	VFSUB V10.D2, V2.D2, V2.D2
	VFSUB V11.D2, V3.D2, V3.D2
	VFSUB V8.D2, V4.D2, V4.D2
	VFSUB V9.D2, V5.D2, V5.D2
	VFSUB V10.D2, V6.D2, V6.D2
	VFSUB V11.D2, V7.D2, V7.D2
	VFMUL V25.D2, V0.D2, V17.D2
	VFMUL V25.D2, V1.D2, V18.D2
	VFMUL V25.D2, V2.D2, V19.D2
	VFMUL V25.D2, V3.D2, V20.D2
	VFMUL V26.D2, V4.D2, V21.D2
	VFMUL V26.D2, V5.D2, V22.D2
	VFMUL V26.D2, V6.D2, V23.D2
	VFMUL V26.D2, V7.D2, V24.D2
	VFMLA V17.D2, V0.D2, V12.D2
	VFMLA V18.D2, V1.D2, V13.D2
	VFMLA V19.D2, V2.D2, V14.D2
	VFMLA V20.D2, V3.D2, V15.D2
	VFMLA V21.D2, V4.D2, V12.D2
	VFMLA V22.D2, V5.D2, V13.D2
	VFMLA V23.D2, V6.D2, V14.D2
	VFMLA V24.D2, V7.D2, V15.D2
	VST1.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R9)
	SUBS $8, R10
	BNE varianceFeatures
	SUB $2, R4
	CMP $2, R4
	BGE variancePair
	CBZ R4, done
row:
	MOVD.P 24(R2), R7
	MOVD.P 24(R3), R8
	ADD R6<<3, R8
	VLD1R (R8), [V0.D2]
	MOVD R0, R9
	LSR $2, R5, R10
	CBNZ R1, variance
	FADDD F0, F16, F16
sumLoop:
	VLD1.P 32(R7), [V1.D2, V2.D2]
	VLD1 (R9), [V3.D2, V4.D2]
	VFMLA V0.D2, V1.D2, V3.D2
	VFMLA V0.D2, V2.D2, V4.D2
	VST1.P [V3.D2, V4.D2], 32(R9)
	SUBS $1, R10
	BNE sumLoop
	AND $3, R5, R10
	CBZ R10, next
sumTail:
	FMOVD.P 8(R7), F1
	FMOVD (R9), F2
	FMADDD F1, F2, F0, F2
	FMOVD.P F2, 8(R9)
	SUBS $1, R10
	BNE sumTail
	B next
variance:
	MOVD R1, R11
varLoop:
	VLD1.P 32(R7), [V1.D2, V2.D2]
	VLD1.P 32(R11), [V5.D2, V6.D2]
	VLD1 (R9), [V3.D2, V4.D2]
	VFSUB V5.D2, V1.D2, V1.D2
	VFSUB V6.D2, V2.D2, V2.D2
	VFMUL V0.D2, V1.D2, V7.D2
	VFMUL V0.D2, V2.D2, V8.D2
	VFMLA V7.D2, V1.D2, V3.D2
	VFMLA V8.D2, V2.D2, V4.D2
	VST1.P [V3.D2, V4.D2], 32(R9)
	SUBS $1, R10
	BNE varLoop
	AND $3, R5, R10
	CBZ R10, next
varTail:
	FMOVD.P 8(R7), F1
	FMOVD.P 8(R11), F3
	FMOVD (R9), F2
	FSUBD F3, F1, F1
	FMULD F0, F1, F4
	FMADDD F1, F2, F4, F2
	FMOVD.P F2, 8(R9)
	SUBS $1, R10
	BNE varTail
next:
	SUBS $1, R4
	BNE row
done:
	FMOVD F16, ret+56(FP)
	RET

// FMLA Vout.2D, Vdata.2D, Vcoeff.D[lane].
#define COV_ADD(out, data, coeff, lane) WORD $(0x4fc01000 | (coeff)<<16 | (data)<<5 | (out) | (lane)<<11)

// Positive n and d, d a multiple of eight. Each tile loads and stores
// its 32 accumulators once per batch of observations. The destination
// starts at row first. Both row bounds are multiples of four.
TEXT ·gramCov4x8(SB), NOSPLIT, $0-56
	MOVD dst+0(FP), R0
	MOVD centered+8(FP), R1
	MOVD weighted+16(FP), R2
	MOVD n+24(FP), R3
	MOVD d+32(FP), R4
	LSL $3, R4, R5
	MOVD first+40(FP), R6
	MOVD last+48(FP), R4
covRows:
	MOVD ZR, R7
covCols:
	ADD R7<<3, R0, R8
	ADD R5, R8, R9
	ADD R5, R9, R10
	ADD R5, R10, R11
	VLD1 (R8), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R9), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1 (R10), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1 (R11), [V12.D2, V13.D2, V14.D2, V15.D2]
	ADD R7<<3, R1, R12
	ADD R6<<3, R2, R13
	MOVD R3, R14
covSamples:
	VLD1 (R12), [V16.D2, V17.D2, V18.D2, V19.D2]
	VLD1 (R13), [V20.D2, V21.D2]
	COV_ADD(0, 16, 20, 0)
	COV_ADD(1, 17, 20, 0)
	COV_ADD(2, 18, 20, 0)
	COV_ADD(3, 19, 20, 0)
	COV_ADD(4, 16, 20, 1)
	COV_ADD(5, 17, 20, 1)
	COV_ADD(6, 18, 20, 1)
	COV_ADD(7, 19, 20, 1)
	COV_ADD(8, 16, 21, 0)
	COV_ADD(9, 17, 21, 0)
	COV_ADD(10, 18, 21, 0)
	COV_ADD(11, 19, 21, 0)
	COV_ADD(12, 16, 21, 1)
	COV_ADD(13, 17, 21, 1)
	COV_ADD(14, 18, 21, 1)
	COV_ADD(15, 19, 21, 1)
	ADD R5, R12
	ADD R5, R13
	SUBS $1, R14
	BNE covSamples
	VST1 [V0.D2, V1.D2, V2.D2, V3.D2], (R8)
	VST1 [V4.D2, V5.D2, V6.D2, V7.D2], (R9)
	VST1 [V8.D2, V9.D2, V10.D2, V11.D2], (R10)
	VST1 [V12.D2, V13.D2, V14.D2, V15.D2], (R11)
	ADD $8, R7
	CMP R6, R7
	BLE covCols
	ADD R5<<2, R0
	ADD $4, R6
	CMP R4, R6
	BLT covRows
	RET

// Pack n validated observations, d a positive multiple of eight.
// Round the weighted differences before the covariance multiplication.
TEXT ·gmmPackMoments(SB), NOSPLIT, $0-64
	MOVD raw+0(FP), R0
	MOVD weighted+8(FP), R1
	MOVD mean+16(FP), R2
	MOVD rows+24(FP), R3
	MOVD resp+32(FP), R4
	MOVD n+40(FP), R5
	MOVD d+48(FP), R6
	MOVD c+56(FP), R7
packRow:
	MOVD.P 24(R3), R8
	MOVD.P 24(R4), R9
	ADD R7<<3, R9
	VLD1R (R9), [V12.D2]
	MOVD R2, R10
	MOVD R6, R11
packCols:
	VLD1.P 64(R8), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R10), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFSUB V4.D2, V0.D2, V0.D2
	VFSUB V5.D2, V1.D2, V1.D2
	VFSUB V6.D2, V2.D2, V2.D2
	VFSUB V7.D2, V3.D2, V3.D2
	VFMUL V12.D2, V0.D2, V8.D2
	VFMUL V12.D2, V1.D2, V9.D2
	VFMUL V12.D2, V2.D2, V10.D2
	VFMUL V12.D2, V3.D2, V11.D2
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R1)
	SUBS $8, R11
	BNE packCols
	SUBS $1, R5
	BNE packRow
	RET
