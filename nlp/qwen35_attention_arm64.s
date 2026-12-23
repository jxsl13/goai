#include "textflag.h"

// Four score lanes correspond to independent keys. The transpose places
// the same feature from each key in one vector, and each lane accumulates
// features in the scalar order.
TEXT ·qwen35AttentionScoresNeon(SB), NOSPLIT, $0-52
	MOVD scores+0(FP), R0
	MOVD query+8(FP), R1
	MOVD keys+16(FP), R2
	MOVD tokens+24(FP), R3
	MOVD width+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $2, R5, R5
	LSR $2, R4, R4
	LSR $2, R3, R3
	FMOVS scale+48(FP), F17
	VDUP V17.S[0], V17.S4
scoreTile:
	MOVD R2, R6
	ADD R5, R6, R7
	ADD R5, R7, R8
	ADD R5, R8, R9
	ADD R5, R9, R2
	MOVD R1, R10
	MOVD R4, R11
	VEOR V16.B16, V16.B16, V16.B16
scoreFeatures:
	VLD1.P 16(R6), [V0.S4]
	VLD1.P 16(R7), [V1.S4]
	VLD1.P 16(R8), [V2.S4]
	VLD1.P 16(R9), [V3.S4]
	VLD1.P 16(R10), [V4.S4]
	VTRN1 V1.S4, V0.S4, V5.S4
	VTRN2 V1.S4, V0.S4, V6.S4
	VTRN1 V3.S4, V2.S4, V7.S4
	VTRN2 V3.S4, V2.S4, V8.S4
	VTRN1 V7.D2, V5.D2, V20.D2
	VTRN1 V8.D2, V6.D2, V21.D2
	VTRN2 V7.D2, V5.D2, V22.D2
	VTRN2 V8.D2, V6.D2, V23.D2
	VDUP V4.S[0], V24.S4
	VDUP V4.S[1], V25.S4
	VDUP V4.S[2], V26.S4
	VDUP V4.S[3], V27.S4
	VFMLA V24.S4, V20.S4, V16.S4
	VFMLA V25.S4, V21.S4, V16.S4
	VFMLA V26.S4, V22.S4, V16.S4
	VFMLA V27.S4, V23.S4, V16.S4
	SUBS $1, R11, R11
	BNE scoreFeatures
	VFMUL V17.S4, V16.S4, V16.S4
	VST1.P [V16.S4], 16(R0)
	SUBS $1, R3, R3
	BNE scoreTile
	RET

// Each four-vector tile stays in registers across the complete sequence.
// Each lane retains the scalar token order.
TEXT ·qwen35AttentionValuesNeon(SB), NOSPLIT, $0-48
	MOVD out+0(FP), R0
	MOVD values+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD tokens+24(FP), R3
	MOVD width+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $2, R5, R5
	LSR $4, R4, R4
valueTile:
	VLD1 (R0), [V16.S4, V17.S4, V18.S4, V19.S4]
	MOVD R1, R6
	MOVD R2, R7
	MOVD R3, R8
valueTokens:
	VLD1 (R6), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1R.P 4(R7), [V4.S4]
	VFMLA V4.S4, V0.S4, V16.S4
	VFMLA V4.S4, V1.S4, V17.S4
	VFMLA V4.S4, V2.S4, V18.S4
	VFMLA V4.S4, V3.S4, V19.S4
	ADD R5, R6, R6
	SUBS $1, R8, R8
	BNE valueTokens
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R0)
	ADD $64, R1, R1
	SUBS $1, R4, R4
	BNE valueTile
	RET
