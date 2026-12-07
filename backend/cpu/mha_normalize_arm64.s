#include "textflag.h"

// Keep a full division in each lane. Multiplying by the reciprocal would
// round twice and can change attention outputs and gradients.
TEXT ·divideAttentionRowNEON(SB), NOSPLIT, $0-24
	MOVD row+0(FP), R0
	MOVD count+8(FP), R1
	FMOVD sum+16(FP), F16
	VDUP V16.D[0], V16.D2
	MOVD R0, R2
normalize8:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	WORD $0x6E70FC00 // FDIV V0.2D, V0.2D, V16.2D
	WORD $0x6E70FC21 // FDIV V1.2D, V1.2D, V16.2D
	WORD $0x6E70FC42 // FDIV V2.2D, V2.2D, V16.2D
	WORD $0x6E70FC63 // FDIV V3.2D, V3.2D, V16.2D
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R2)
	SUBS $8, R1, R1
	BNE normalize8
	RET
