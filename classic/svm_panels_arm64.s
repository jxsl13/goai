//go:build !purego

#include "textflag.h"

// A panel has eight samples per feature. Keep each sample in its own
// lane and accumulate features in scalar order, without a horizontal sum.
#define ARGS() \
	MOVD dst+0(FP), R0; \
	MOVD query+8(FP), R1; \
	MOVD panels+16(FP), R2; \
	MOVD groups+24(FP), R3; \
	MOVD width+32(FP), R4

#define RESET() \
	MOVD R1, R5; \
	MOVD R4, R6; \
	VEOR V0.B16, V0.B16, V0.B16; \
	VEOR V1.B16, V1.B16, V1.B16; \
	VEOR V2.B16, V2.B16, V2.B16; \
	VEOR V3.B16, V3.B16, V3.B16

TEXT ·svcDot8(SB), NOSPLIT, $0-40
	ARGS()
	// Two eight-row panels can share a query load. R7 points to the
	// same feature in the following panel. Leave one odd panel below.
	CMP $2, R3
	BLT group
two:
	RESET()
	ADD R4<<6, R2, R7
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
features:
	VLD1R.P 8(R5), [V4.D2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VLD1.P 64(R7), [V13.D2, V14.D2, V15.D2, V16.D2]
	VFMLA V4.D2, V5.D2, V0.D2
	VFMLA V4.D2, V6.D2, V1.D2
	VFMLA V4.D2, V7.D2, V2.D2
	VFMLA V4.D2, V8.D2, V3.D2
	VFMLA V4.D2, V13.D2, V9.D2
	VFMLA V4.D2, V14.D2, V10.D2
	VFMLA V4.D2, V15.D2, V11.D2
	VFMLA V4.D2, V16.D2, V12.D2
	SUBS $1, R6
	BNE features
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	VST1.P [V9.D2, V10.D2, V11.D2, V12.D2], 64(R0)
	MOVD R7, R2
	SUB $2, R3
	CMP $2, R3
	BGE two
	CBZ R3, done
group:
	RESET()
dot:
	VLD1R.P 8(R5), [V4.D2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VFMLA V4.D2, V5.D2, V0.D2
	VFMLA V4.D2, V6.D2, V1.D2
	VFMLA V4.D2, V7.D2, V2.D2
	VFMLA V4.D2, V8.D2, V3.D2
	SUBS $1, R6
	BNE dot
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	SUBS $1, R3
	BNE group
done:
	RET

TEXT ·svcDistance8(SB), NOSPLIT, $0-40
	ARGS()
	// Two eight-row panels can share a query load. R7 points to the
	// same feature in the following panel. Leave one odd panel below.
	CMP $2, R3
	BLT group
two:
	RESET()
	ADD R4<<6, R2, R7
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
features:
	VLD1R.P 8(R5), [V4.D2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VLD1.P 64(R7), [V13.D2, V14.D2, V15.D2, V16.D2]
	VFSUB V5.D2, V4.D2, V5.D2
	VFSUB V6.D2, V4.D2, V6.D2
	VFSUB V7.D2, V4.D2, V7.D2
	VFSUB V8.D2, V4.D2, V8.D2
	VFSUB V13.D2, V4.D2, V13.D2
	VFSUB V14.D2, V4.D2, V14.D2
	VFSUB V15.D2, V4.D2, V15.D2
	VFSUB V16.D2, V4.D2, V16.D2
	VFMLA V5.D2, V5.D2, V0.D2
	VFMLA V6.D2, V6.D2, V1.D2
	VFMLA V7.D2, V7.D2, V2.D2
	VFMLA V8.D2, V8.D2, V3.D2
	VFMLA V13.D2, V13.D2, V9.D2
	VFMLA V14.D2, V14.D2, V10.D2
	VFMLA V15.D2, V15.D2, V11.D2
	VFMLA V16.D2, V16.D2, V12.D2
	SUBS $1, R6
	BNE features
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	VST1.P [V9.D2, V10.D2, V11.D2, V12.D2], 64(R0)
	MOVD R7, R2
	SUB $2, R3
	CMP $2, R3
	BGE two
	CBZ R3, done
group:
	RESET()
distance:
	VLD1R.P 8(R5), [V4.D2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VFSUB V5.D2, V4.D2, V5.D2
	VFSUB V6.D2, V4.D2, V6.D2
	VFSUB V7.D2, V4.D2, V7.D2
	VFSUB V8.D2, V4.D2, V8.D2
	VFMLA V5.D2, V5.D2, V0.D2
	VFMLA V6.D2, V6.D2, V1.D2
	VFMLA V7.D2, V7.D2, V2.D2
	VFMLA V8.D2, V8.D2, V3.D2
	SUBS $1, R6
	BNE distance
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	SUBS $1, R3
	BNE group
done:
	RET

// Dot product and absolute input sum for sign screening. Only this
// guarded label path may reassociate a reduction across features.
// Each validated input slice header occupies three words on arm64.
// Stop before the first ambiguous row so Go can evaluate it in
// support order. The returned count excludes that row.
TEXT ·svcLinearPrefix(SB), NOSPLIT, $0-96
	MOVD rows+0(FP), R3
	MOVD weights+8(FP), R4
	MOVD out+16(FP), R5
	MOVD n+24(FP), R7
	MOVD width+32(FP), R10
	LSR $3, R10, R8
	FMOVD bias+40(FP), F16
	FMOVD biasError+48(FP), F17
	FMOVD weightError+56(FP), F18
	FMOVD limit+64(FP), F19
	FMOVD neg+72(FP), F20
	FMOVD pos+80(FP), F21
	FMOVD ZR, F22
row:
	MOVD.P 24(R3), R0
	MOVD R4, R1
	VLD1.P 64(R0), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1.P 64(R1), [V12.D2, V13.D2, V14.D2, V15.D2]
	VFMUL V8.D2, V12.D2, V0.D2
	VFMUL V9.D2, V13.D2, V1.D2
	VFMUL V10.D2, V14.D2, V2.D2
	VFMUL V11.D2, V15.D2, V3.D2
	VFABS V8.D2, V4.D2
	VFABS V9.D2, V5.D2
	VFABS V10.D2, V6.D2
	VFABS V11.D2, V7.D2
	SUBS $1, R8, R2
	BEQ tail
features:
	VLD1.P 64(R0), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1.P 64(R1), [V12.D2, V13.D2, V14.D2, V15.D2]
	VFMLA V8.D2, V12.D2, V0.D2
	VFMLA V9.D2, V13.D2, V1.D2
	VFMLA V10.D2, V14.D2, V2.D2
	VFMLA V11.D2, V15.D2, V3.D2
	VFABS V8.D2, V8.D2
	VFABS V9.D2, V9.D2
	VFABS V10.D2, V10.D2
	VFABS V11.D2, V11.D2
	VFADD V8.D2, V4.D2, V4.D2
	VFADD V9.D2, V5.D2, V5.D2
	VFADD V10.D2, V6.D2, V6.D2
	VFADD V11.D2, V7.D2, V7.D2
	SUBS $1, R2
	BNE features
tail:
	TBZ $2, R10, two
	VLD1.P 32(R0), [V8.D2, V9.D2]
	VLD1.P 32(R1), [V12.D2, V13.D2]
	VFMLA V8.D2, V12.D2, V0.D2
	VFMLA V9.D2, V13.D2, V1.D2
	VFABS V8.D2, V8.D2
	VFABS V9.D2, V9.D2
	VFADD V8.D2, V4.D2, V4.D2
	VFADD V9.D2, V5.D2, V5.D2
two:
	TBZ $1, R10, one
	VLD1.P 16(R0), [V8.D2]
	VLD1.P 16(R1), [V12.D2]
	VFMLA V8.D2, V12.D2, V2.D2
	VFABS V8.D2, V8.D2
	VFADD V8.D2, V6.D2, V6.D2
one:
	TBZ $0, R10, reduce
	FMOVD (R0), F8
	FMOVD (R1), F12
	VFMLA V8.D2, V12.D2, V3.D2
	VFABS V8.D2, V8.D2
	VFADD V8.D2, V7.D2, V7.D2
reduce:
	VFADD V0.D2, V1.D2, V0.D2
	VFADD V2.D2, V3.D2, V2.D2
	VFADD V4.D2, V5.D2, V4.D2
	VFADD V6.D2, V7.D2, V6.D2
	VFADD V0.D2, V2.D2, V0.D2
	VFADD V4.D2, V6.D2, V4.D2
	VFADDP V4.D2, V0.D2, V0.D2
	VMOV V0.D[1], R9
	FMOVD R9, F1
	FCMPD F19, F1
	BHI done
	FADDD F16, F0, F0
	FMULD F18, F1, F1
	FADDD F17, F1, F1
	FABSD F0, F2
	FCMPD F1, F2
	BLE done
	FCMPD F22, F0
	FCSELD GE, F21, F20, F3
	FMOVD.P F3, 8(R5)
	SUBS $1, R7
	BNE row
done:
	MOVD n+24(FP), R9
	SUB R7, R9, R9
	MOVD R9, ret+88(FP)
	RET
