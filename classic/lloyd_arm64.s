//go:build !purego

#include "textflag.h"

// Four rows at a time, two centers per iteration. Transpose the scores
// into pairs of rows so all comparisons run in original center order.
#define SCORES() \
	VLD1.P 16(R1), [V0.D2]; \
	VLD1.P 16(R6), [V1.D2]; \
	VLD1.P 16(R7), [V2.D2]; \
	VLD1.P 16(R8), [V3.D2]; \
	VLD1.P 16(R9), [V4.D2]; \
	VFADD V0.D2, V0.D2, V0.D2; \
	VFADD V1.D2, V1.D2, V1.D2; \
	VFADD V2.D2, V2.D2, V2.D2; \
	VFADD V3.D2, V3.D2, V3.D2; \
	VFSUB V0.D2, V4.D2, V0.D2; \
	VFSUB V1.D2, V4.D2, V1.D2; \
	VFSUB V2.D2, V4.D2, V2.D2; \
	VFSUB V3.D2, V4.D2, V3.D2; \
	VZIP1 V1.D2, V0.D2, V5.D2; \
	VZIP2 V1.D2, V0.D2, V6.D2; \
	VZIP1 V3.D2, V2.D2, V7.D2; \
	VZIP2 V3.D2, V2.D2, V8.D2

// Select the candidate and its index only for a strict improvement.
#define CONSIDER(a, b) \
	VADD V20.D2, V21.D2, V21.D2; \
	VFCMGT a.D2, V10.D2, V14.D2; \
	VFCMGT b.D2, V11.D2, V15.D2; \
	VBIT V14.B16, a.B16, V10.B16; \
	VBIT V15.B16, b.B16, V11.B16; \
	VBIT V14.B16, V21.B16, V12.B16; \
	VBIT V15.B16, V21.B16, V13.B16

TEXT ·lloydAssign4(SB), NOSPLIT, $0-48
	MOVD labels+0(FP), R0
	MOVD scores+8(FP), R1
	MOVD norms+16(FP), R2
	MOVD blocks+24(FP), R3
	MOVD k+32(FP), R4
	LSL $3, R4, R5
	MOVD $1, R10
	VDUP R10, V20.D2
	VEOR V22.B16, V22.B16, V22.B16
block:
	ADD R5, R1, R6
	ADD R5, R6, R7
	ADD R5, R7, R8
	MOVD R2, R9
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	SCORES()
	VMOV V5.B16, V10.B16
	VMOV V7.B16, V11.B16
	CONSIDER(V6, V8)
	SUB $2, R4, R10
	CMP $2, R10
	BLT tail
pair:
	SCORES()
	CONSIDER(V5, V7)
	CONSIDER(V6, V8)
	SUB $2, R10, R10
	CMP $2, R10
	BGE pair
tail:
	CBZ R10, store
	// One center remains. Load only one scalar from each row.
	FMOVD (R1), F0
	FMOVD (R6), F1
	FMOVD (R7), F2
	FMOVD.P 8(R8), F3
	VLD1R (R9), [V4.D2]
	VZIP1 V1.D2, V0.D2, V5.D2
	VZIP1 V3.D2, V2.D2, V7.D2
	VFADD V5.D2, V5.D2, V5.D2
	VFADD V7.D2, V7.D2, V7.D2
	VFSUB V5.D2, V4.D2, V5.D2
	VFSUB V7.D2, V4.D2, V7.D2
	CONSIDER(V5, V7)
store:
	VLD1 (R0), [V16.D2, V17.D2]
	VEOR V16.B16, V12.B16, V16.B16
	VEOR V17.B16, V13.B16, V17.B16
	VORR V16.B16, V22.B16, V22.B16
	VORR V17.B16, V22.B16, V22.B16
	VST1.P [V12.D2, V13.D2], 32(R0)
	MOVD R8, R1
	SUBS $1, R3, R3
	BNE block
	VMOV V22.D[0], R10
	VMOV V22.D[1], R11
	ORR R10, R11, R10
	MOVD R10, ret+40(FP)
	RET

// Sum adjacent columns together, keeping the rows strictly sequential.
TEXT ·lloydAddRows(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD labels+8(FP), R1
	MOVD counts+16(FP), R2
	MOVD sums+24(FP), R3
	MOVD n+32(FP), R4
	MOVD d+40(FP), R5
	LSL $3, R5, R6
row:
	MOVD.P 8(R1), R7
	MADD R6, R3, R7, R8
	ADD R7<<3, R2, R9
	MOVD (R9), R10
	ADD $1, R10
	MOVD R10, (R9)
	MOVD R5, R11
	CMP $8, R11
	BLT four
eight:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R8), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFADD V0.D2, V4.D2, V4.D2
	VFADD V1.D2, V5.D2, V5.D2
	VFADD V2.D2, V6.D2, V6.D2
	VFADD V3.D2, V7.D2, V7.D2
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R8)
	SUB $8, R11
	CMP $8, R11
	BGE eight
four:
	TBZ $2, R11, two
	VLD1.P 32(R0), [V0.D2, V1.D2]
	VLD1 (R8), [V4.D2, V5.D2]
	VFADD V0.D2, V4.D2, V4.D2
	VFADD V1.D2, V5.D2, V5.D2
	VST1.P [V4.D2, V5.D2], 32(R8)
two:
	TBZ $1, R11, one
	VLD1.P 16(R0), [V0.D2]
	VLD1 (R8), [V4.D2]
	VFADD V0.D2, V4.D2, V4.D2
	VST1.P [V4.D2], 16(R8)
one:
	TBZ $0, R11, next
	FMOVD.P 8(R0), F0
	FMOVD (R8), F4
	FADDD F0, F4, F4
	FMOVD F4, (R8)
next:
	SUBS $1, R4, R4
	BNE row
	RET
