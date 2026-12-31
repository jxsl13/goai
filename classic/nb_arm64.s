//go:build !purego && !race

#include "textflag.h"

// Four validated rows share Gaussian parameters. Compute two features
// at once, then add their terms separately in ascending feature order.
TEXT ·nbScorePairs(SB), NOSPLIT, $0-56
	MOVD out+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD theta+16(FP), R2
	MOVD norm+24(FP), R3
	MOVD inv+32(FP), R4
	MOVD pairs+40(FP), R5
	MOVD prior+48(FP), R6
	VDUP R6, V0.D2
	VMOV V0.B16, V1.B16
	MOVD $0x3fe0000000000000, R6
	VDUP R6, V2.D2
	MOVD (R1), R7
	MOVD 24(R1), R8
	MOVD 48(R1), R9
	MOVD 72(R1), R10
score:
	VLD1.P 16(R2), [V3.D2]
	VLD1.P 16(R7), [V4.D2]
	VLD1.P 16(R8), [V5.D2]
	VLD1.P 16(R9), [V6.D2]
	VLD1.P 16(R10), [V7.D2]
	VLD1.P 16(R3), [V12.D2]
	VLD1.P 16(R4), [V16.D2]
	VFSUB V3.D2, V4.D2, V4.D2
	VFSUB V3.D2, V5.D2, V5.D2
	VFSUB V3.D2, V6.D2, V6.D2
	VFSUB V3.D2, V7.D2, V7.D2
	VFMUL V2.D2, V4.D2, V8.D2
	VFMUL V2.D2, V5.D2, V9.D2
	VFMUL V2.D2, V6.D2, V10.D2
	VFMUL V2.D2, V7.D2, V11.D2
	VMOV V12.B16, V13.B16
	VMOV V12.B16, V14.B16
	VMOV V12.B16, V15.B16
	VFMUL V4.D2, V8.D2, V8.D2
	VFMUL V5.D2, V9.D2, V9.D2
	VFMUL V6.D2, V10.D2, V10.D2
	VFMUL V7.D2, V11.D2, V11.D2
	VFMLS V16.D2, V8.D2, V12.D2
	VFMLS V16.D2, V9.D2, V13.D2
	VFMLS V16.D2, V10.D2, V14.D2
	VFMLS V16.D2, V11.D2, V15.D2
	VZIP1 V13.D2, V12.D2, V4.D2
	VZIP1 V15.D2, V14.D2, V5.D2
	VZIP2 V13.D2, V12.D2, V6.D2
	VZIP2 V15.D2, V14.D2, V7.D2
	VFADD V4.D2, V0.D2, V0.D2
	VFADD V5.D2, V1.D2, V1.D2
	VFADD V6.D2, V0.D2, V0.D2
	VFADD V7.D2, V1.D2, V1.D2
	SUBS $1, R5
	BNE score
	VST1 [V0.D2, V1.D2], (R0)
	RET

// Each sample is a validated 24-byte slice header. Labels index the
// contiguous class matrices with a stride of d doubles. Width is a
// positive multiple of four within a single worker's feature range.
TEXT ·nbMeanRows(SB), NOSPLIT, $0-64
	MOVD global+0(FP), R6
	MOVD local+8(FP), R7
	MOVD rows+16(FP), R8
	MOVD labels+24(FP), R9
	MOVD n+32(FP), R10
	MOVD d+40(FP), R11
	MOVD start+48(FP), R12
	MOVD width+56(FP), R13
	LSL $3, R11
meanRow:
	MOVD.P 24(R8), R2
	MOVD.P 8(R9), R5
	ADD R12<<3, R2
	MADD R5, R7, R11, R1
	MOVD R6, R0
	MOVD R13, R3
mean:
	VLD1.P 32(R2), [V0.D2, V1.D2]
	VLD1 (R0), [V4.D2, V5.D2]
	VLD1 (R1), [V8.D2, V9.D2]
	VFADD V0.D2, V4.D2, V4.D2
	VFADD V1.D2, V5.D2, V5.D2
	VFADD V0.D2, V8.D2, V8.D2
	VFADD V1.D2, V9.D2, V9.D2
	VST1.P [V4.D2, V5.D2], 32(R0)
	VST1.P [V8.D2, V9.D2], 32(R1)
	SUBS $4, R3
	BNE mean
	SUBS $1, R10
	BNE meanRow
	RET

TEXT ·nbVarianceRows(SB), NOSPLIT, $0-80
	MOVD global+0(FP), R6
	MOVD local+8(FP), R7
	MOVD mean+16(FP), R14
	MOVD theta+24(FP), R15
	MOVD rows+32(FP), R8
	MOVD labels+40(FP), R9
	MOVD n+48(FP), R10
	MOVD d+56(FP), R11
	MOVD start+64(FP), R12
	MOVD width+72(FP), R13
	LSL $3, R11
varianceRow:
	MOVD.P 24(R8), R4
	MOVD.P 8(R9), R5
	ADD R12<<3, R4
	MADD R5, R7, R11, R1
	MADD R5, R15, R11, R3
	MOVD R6, R0
	MOVD R14, R2
	MOVD R13, R5
variance:
	VLD1.P 32(R4), [V0.D2, V1.D2]
	VLD1.P 32(R2), [V4.D2, V5.D2]
	VLD1.P 32(R3), [V8.D2, V9.D2]
	VLD1 (R0), [V12.D2, V13.D2]
	VLD1 (R1), [V16.D2, V17.D2]
	VFSUB V4.D2, V0.D2, V4.D2
	VFSUB V5.D2, V1.D2, V5.D2
	VFSUB V8.D2, V0.D2, V8.D2
	VFSUB V9.D2, V1.D2, V9.D2
	VFMLA V4.D2, V4.D2, V12.D2
	VFMLA V5.D2, V5.D2, V13.D2
	VFMLA V8.D2, V8.D2, V16.D2
	VFMLA V9.D2, V9.D2, V17.D2
	VST1.P [V12.D2, V13.D2], 32(R0)
	VST1.P [V16.D2, V17.D2], 32(R1)
	SUBS $4, R5
	BNE variance
	SUBS $1, R10
	BNE varianceRow
	RET
