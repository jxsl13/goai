//go:build !purego && !race

#include "textflag.h"

// Each lane accumulates one column in row order. Width is a positive
// multiple of eight. Both inputs use double precision for the additions.
#define ADD_EIGHT \
	VLD1 (R5), [V4.D2, V5.D2, V6.D2, V7.D2]; \
	VFADD V0.D2, V4.D2, V4.D2; \
	VFADD V1.D2, V5.D2, V5.D2; \
	VFADD V2.D2, V6.D2, V6.D2; \
	VFADD V3.D2, V7.D2, V7.D2; \
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R5)

TEXT ·absColumns64(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD sums+8(FP), R1
	MOVD width+16(FP), R2
	MOVD n+24(FP), R3
	MOVD stride+32(FP), R4
row64:
	MOVD R1, R5
	MOVD R0, R6
	MOVD R2, R7
loop64:
	VLD1.P 64(R6), [V0.D2, V1.D2, V2.D2, V3.D2]
	VFABS V0.D2, V0.D2
	VFABS V1.D2, V1.D2
	VFABS V2.D2, V2.D2
	VFABS V3.D2, V3.D2
	ADD_EIGHT
	SUBS $8, R7
	BNE loop64
	ADD R4<<3, R0, R0
	SUBS $1, R3
	BNE row64
	RET

TEXT ·absColumns32(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD sums+8(FP), R1
	MOVD width+16(FP), R2
	MOVD n+24(FP), R3
	MOVD stride+32(FP), R4
row32:
	MOVD R1, R5
	MOVD R0, R6
	MOVD R2, R7
loop32:
	VLD1.P 32(R6), [V8.S4, V9.S4]
	VFABS V8.S4, V8.S4
	VFABS V9.S4, V9.S4
	VFCVTL V8.S2, V0.D2
	VFCVTL2 V8.S4, V1.D2
	VFCVTL V9.S2, V2.D2
	VFCVTL2 V9.S4, V3.D2
	ADD_EIGHT
	SUBS $8, R7
	BNE loop32
	ADD R4<<2, R0, R0
	SUBS $1, R3
	BNE row32
	RET
