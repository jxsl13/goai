//go:build !purego && !race

#include "textflag.h"

// A nil second column applies a single coefficient change. For pairs,
// round y*b before the FMA and add the combined update to the old error.
TEXT ·svcGradient8(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD n+24(FP), R3
	MOVD x+32(FP), R4
	MOVD y+40(FP), R5
	VDUP R4, V16.D2
	VDUP R5, V17.D2
	CBZ R2, single
pair:
	VLD1.P 64(R2), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1 (R0), [V8.D2, V9.D2, V10.D2, V11.D2]
	VFMUL V17.D2, V0.D2, V0.D2
	VFMUL V17.D2, V1.D2, V1.D2
	VFMUL V17.D2, V2.D2, V2.D2
	VFMUL V17.D2, V3.D2, V3.D2
	VFMLA V16.D2, V4.D2, V0.D2
	VFMLA V16.D2, V5.D2, V1.D2
	VFMLA V16.D2, V6.D2, V2.D2
	VFMLA V16.D2, V7.D2, V3.D2
	VFADD V0.D2, V8.D2, V8.D2
	VFADD V1.D2, V9.D2, V9.D2
	VFADD V2.D2, V10.D2, V10.D2
	VFADD V3.D2, V11.D2, V11.D2
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
	SUBS $8, R3
	BNE pair
	RET
single:
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1 (R0), [V8.D2, V9.D2, V10.D2, V11.D2]
	VFMLA V16.D2, V4.D2, V8.D2
	VFMLA V16.D2, V5.D2, V9.D2
	VFMLA V16.D2, V6.D2, V10.D2
	VFMLA V16.D2, V7.D2, V11.D2
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
	SUBS $8, R3
	BNE single
	RET

// Each pair of 64-bit masks has bits only for valid observation indices.
// Visit the set bits from low to high. LS after FCMP means ordered <=,
// retaining the last low-error index on ties and skipping NaNs.
TEXT ·svcMinUp(SB), NOSPLIT, $0-40
	MOVD sets+0(FP), R0
	MOVD e+8(FP), R1
	MOVD count+16(FP), R2
	MOVD $-1, R3
	MOVD $0x7ff0000000000000, R4
	FMOVD R4, F0
	MOVD ZR, R5
block:
	MOVD.P 16(R0), R6
	CBZ R6, next
bit:
	RBIT R6, R7
	CLZ R7, R7
	ADD R5, R7
	FMOVD (R1)(R7<<3), F1
	SUB $1, R6, R8
	AND R8, R6
	FCMPD F0, F1
	FCSELD LS, F1, F0, F0
	CSEL LS, R7, R3, R3
	CBNZ R6, bit
next:
	ADD $64, R5
	SUBS $1, R2
	BNE block
	MOVD R3, index+24(FP)
	FMOVD F0, minimum+32(FP)
	RET

// Compute the maximum low-set error and select the last minimizer of
// -(error-up)^2/curvature among positive differences.
TEXT ·svcPartner(SB), NOSPLIT, $0-88
	MOVD sets+0(FP), R0
	ADD $8, R0
	MOVD e+8(FP), R1
	MOVD diag+16(FP), R2
	MOVD ki+24(FP), R3
	MOVD count+32(FP), R4
	FMOVD kii+40(FP), F0
	FMOVD up+48(FP), F1
	FMOVD tau+56(FP), F2
	MOVD $0x7ff0000000000000, R5
	FMOVD R5, F3
	FNEGD F3, F4
	FMOVD ZR, F5
	MOVD $-1, R6
	MOVD ZR, R7
block:
	MOVD.P 16(R0), R8
	CBZ R8, next
bit:
	RBIT R8, R9
	CLZ R9, R9
	ADD R7, R9
	FMOVD (R1)(R9<<3), F6
	SUB $1, R8, R10
	AND R10, R8
	FSUBD F1, F6, F7
	FCMPD F4, F6
	FCSELD GT, F6, F4, F4
	FCMPD $0.0, F7
	BLE skip
	FMOVD (R2)(R9<<3), F8
	FMOVD (R3)(R9<<3), F9
	FADDD F0, F8, F8
	FADDD F9, F9, F9
	FMULD F7, F7, F7
	FSUBD F9, F8, F8
	FNEGD F7, F7
	FCMPD $0.0, F8
	FCSELD LS, F2, F8, F8
	FDIVD F8, F7, F7
	FCMPD F3, F7
	FCSELD LS, F7, F3, F3
	FCSELD LS, F8, F5, F5
	CSEL LS, R9, R6, R6
skip:
	CBNZ R8, bit
next:
	ADD $64, R7
	SUBS $1, R4
	BNE block
	MOVD R6, index+64(FP)
	FMOVD F5, curvature+72(FP)
	FMOVD F4, maximum+80(FP)
	RET
