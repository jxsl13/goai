//go:build darwin && arm64 && goexperiment.simd

#include "textflag.h"

// Compute 16 integer distance bounds per tile. The output has one nibble
// per point, set when its score is at or below limit.
// Go assembly has no UDOT mnemonic. The four WORDs below encode UDOT.
TEXT ·knnDotMasks(SB), NOSPLIT, $0-52
	MOVD dst+0(FP), R0
	MOVD codes+8(FP), R1
	MOVD q+16(FP), R2
	MOVD norms+24(FP), R3
	MOVD groups+32(FP), R4
	MOVD tiles+40(FP), R5
	FMOVS limit+48(FP), F9
	VDUP V9.S[0], V9.S4
mask_tile:
	MOVD R2, R6
	MOVD R4, R7
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
mask_dimension:
	VLD1R.P 4(R6), [V4.S4]
	VLD1.P 64(R1), [V5.B16, V6.B16, V7.B16, V8.B16]
	WORD $0x6E8494A0 // UDOT V0.4S, V5.16B, V4.16B
	WORD $0x6E8494C1 // UDOT V1.4S, V6.16B, V4.16B
	WORD $0x6E8494E2 // UDOT V2.4S, V7.16B, V4.16B
	WORD $0x6E849503 // UDOT V3.4S, V8.16B, V4.16B
	SUBS $1, R7, R7
	BNE mask_dimension
	VLD1.P 64(R3), [V5.S4, V6.S4, V7.S4, V8.S4]
	VSHL $1, V0.S4, V0.S4
	VSHL $1, V1.S4, V1.S4
	VSHL $1, V2.S4, V2.S4
	VSHL $1, V3.S4, V3.S4
	VSUB V0.S4, V5.S4, V0.S4
	VSUB V1.S4, V6.S4, V1.S4
	VSUB V2.S4, V7.S4, V2.S4
	VSUB V3.S4, V8.S4, V3.S4
	VCMGE V0.S4, V9.S4, V0.S4
	VCMGE V1.S4, V9.S4, V1.S4
	VCMGE V2.S4, V9.S4, V2.S4
	VCMGE V3.S4, V9.S4, V3.S4
	VUZP1 V1.H8, V0.H8, V0.H8
	VUZP1 V3.H8, V2.H8, V2.H8
	VUZP1 V2.B16, V0.B16, V0.B16
	VSHRN $4, V0.H8, V0.B8
	FMOVD.P F0, 8(R0)
	SUBS $1, R5, R5
	BNE mask_tile
	RET
