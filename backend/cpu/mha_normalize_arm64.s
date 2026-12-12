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

// Scale eight finite scores at a time and keep the peak in vector lanes.
TEXT ·scaleAttentionScoresNEON(SB), NOSPLIT, $0-32
	MOVD scores+0(FP), R0
	MOVD count+8(FP), R1
	FMOVD scale+16(FP), F5
	VDUP V5.D[0], V5.D2
	MOVD $0xfff0000000000000, R2
	VDUP R2, V4.D2
scale_loop:
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VFMUL V5.D2, V0.D2, V0.D2
	VFMUL V5.D2, V1.D2, V1.D2
	VFMUL V5.D2, V2.D2, V2.D2
	VFMUL V5.D2, V3.D2, V3.D2
	VFMAX V1.D2, V0.D2, V6.D2
	VFMAX V3.D2, V2.D2, V7.D2
	VFMAX V7.D2, V6.D2, V6.D2
	VFMAX V6.D2, V4.D2, V4.D2
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	SUBS $8, R1, R1
	BNE scale_loop
	VFMAXP V4.D2, V4.D2, V4.D2
	FMOVD F4, ret+24(FP)
	RET
