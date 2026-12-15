#include "textflag.h"

// Four output windows at stride two. Ordered comparisons ignore NaNs and
// retain the first equal tap, including the sign of a tie between zeros.
#define TAKE(V) \
	VFCMGT V16.S4, V.S4, V5.S4; \
	VBSL V16.B16, V.B16, V5.B16; \
	VMOV V5.B16, V16.B16

#define ROW(R) \
	VLD1 (R), [V0.S4, V1.S4]; \
	VUZP1 V1.S4, V0.S4, V2.S4; \
	VUZP2 V1.S4, V0.S4, V3.S4; \
	TAKE(V2); \
	TAKE(V3); \
	ADD $8, R, R5; \
	VLD1 (R5), [V0.S4, V1.S4]; \
	VUZP1 V1.S4, V0.S4, V2.S4; \
	TAKE(V2); \
	ADD $32, R, R

TEXT ·maxPool3x3NEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD row0+8(FP), R1
	MOVD row1+16(FP), R2
	MOVD row2+24(FP), R3
	MOVD groups+32(FP), R4
	MOVW $0xff800000, R6
	VDUP R6, V17.S4
loop:
	VMOV V17.B16, V16.B16
	ROW(R1)
	ROW(R2)
	ROW(R3)
	VST1.P [V16.S4], 16(R0)
	SUBS $1, R4, R4
	BNE loop
	RET
