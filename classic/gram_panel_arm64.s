//go:build !purego && !race

#include "textflag.h"

// Four validated rows share each load of the running sum. Keep each
// column's additions in input order. Width is at least eight.
TEXT ·pcaSum4(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD groups+16(FP), R2
	MOVD width+24(FP), R3
group:
	MOVD.P 24(R1), R4
	MOVD.P 24(R1), R5
	MOVD.P 24(R1), R6
	MOVD.P 24(R1), R7
	MOVD R0, R8
	MOVD R3, R9
columns:
	VLD1 (R8), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R4), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1.P 64(R5), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1.P 64(R6), [V12.D2, V13.D2, V14.D2, V15.D2]
	VLD1.P 64(R7), [V16.D2, V17.D2, V18.D2, V19.D2]
	VFADD V4.D2, V0.D2, V0.D2
	VFADD V5.D2, V1.D2, V1.D2
	VFADD V6.D2, V2.D2, V2.D2
	VFADD V7.D2, V3.D2, V3.D2
	VFADD V8.D2, V0.D2, V0.D2
	VFADD V9.D2, V1.D2, V1.D2
	VFADD V10.D2, V2.D2, V2.D2
	VFADD V11.D2, V3.D2, V3.D2
	VFADD V12.D2, V0.D2, V0.D2
	VFADD V13.D2, V1.D2, V1.D2
	VFADD V14.D2, V2.D2, V2.D2
	VFADD V15.D2, V3.D2, V3.D2
	VFADD V16.D2, V0.D2, V0.D2
	VFADD V17.D2, V1.D2, V1.D2
	VFADD V18.D2, V2.D2, V2.D2
	VFADD V19.D2, V3.D2, V3.D2
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R8)
	SUBS $8, R9
	CMP $8, R9
	BGE columns
tail:
	CMP $2, R9
	BLT scalar
	VLD1 (R8), [V0.D2]
	VLD1.P 16(R4), [V1.D2]
	VLD1.P 16(R5), [V2.D2]
	VLD1.P 16(R6), [V3.D2]
	VLD1.P 16(R7), [V4.D2]
	VFADD V1.D2, V0.D2, V0.D2
	VFADD V2.D2, V0.D2, V0.D2
	VFADD V3.D2, V0.D2, V0.D2
	VFADD V4.D2, V0.D2, V0.D2
	VST1.P [V0.D2], 16(R8)
	SUB $2, R9
	B tail
scalar:
	CBZ R9, next
	FMOVD (R8), F0
	FMOVD (R4), F1
	FMOVD (R5), F2
	FMOVD (R6), F3
	FMOVD (R7), F4
	FADDD F1, F0, F0
	FADDD F2, F0, F0
	FADDD F3, F0, F0
	FADDD F4, F0, F0
	FMOVD F0, (R8)
next:
	SUBS $1, R2
	BNE group
	RET
