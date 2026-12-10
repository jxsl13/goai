//go:build arm64

#include "textflag.h"

// Widen sixteen signed bytes and multiply them by the Q8_0 block scale.
#define DEQUANT_Q8(SRC) \
	VTBL V24.B16, [SRC.B16], V8.B16; \
	VTBL V25.B16, [SRC.B16], V9.B16; \
	VTBL V26.B16, [SRC.B16], V10.B16; \
	VTBL V27.B16, [SRC.B16], V11.B16; \
	WORD $0x4F28E508; /* SCVTF V8.4S, V8.4S, #24 */ \
	WORD $0x4F28E529; /* SCVTF V9.4S, V9.4S, #24 */ \
	WORD $0x4F28E54A; /* SCVTF V10.4S, V10.4S, #24 */ \
	WORD $0x4F28E56B; /* SCVTF V11.4S, V11.4S, #24 */ \
	WORD $0x6E3CDD08; /* FMUL V8.4S, V8.4S, V28.4S */ \
	WORD $0x6E3CDD29; /* FMUL V9.4S, V9.4S, V28.4S */ \
	WORD $0x6E3CDD4A; /* FMUL V10.4S, V10.4S, V28.4S */ \
	WORD $0x6E3CDD6B; /* FMUL V11.4S, V11.4S, V28.4S */

#define DOT_Q8(SRC) \
	DEQUANT_Q8(SRC); \
	VLD1 (R5), [V12.S4, V13.S4, V14.S4, V15.S4]; \
	VFMLA V8.S4, V12.S4, V16.S4; \
	VFMLA V9.S4, V13.S4, V17.S4; \
	VFMLA V10.S4, V14.S4, V18.S4; \
	VFMLA V11.S4, V15.S4, V19.S4

// func dotQ8RowNeon(x *float32, raw *byte, f16 *float32, indexes *byte, blocks int) float32
TEXT ·dotQ8RowNeon(SB), NOSPLIT, $0-44
	MOVD x+0(FP), R0
	MOVD raw+8(FP), R1
	MOVD f16+16(FP), R2
	MOVD indexes+24(FP), R3
	MOVD blocks+32(FP), R7

	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

block:
	MOVHU (R1), R4
	LSL $2, R4, R4
	ADD R2, R4, R4
	VLD1R (R4), [V28.S4]
	ADD $2, R1, R6
	VLD1 (R6), [V0.B16, V1.B16]

	MOVD R0, R5
	DOT_Q8(V0)
	ADD $64, R0, R5
	DOT_Q8(V1)

	ADD $128, R0, R0
	ADD $34, R1, R1
	SUBS $1, R7, R7
	BNE block

	WORD $0x4E31D610 // FADD V16.4S, V16.4S, V17.4S
	WORD $0x4E33D652 // FADD V18.4S, V18.4S, V19.4S
	WORD $0x4E32D610 // FADD V16.4S, V16.4S, V18.4S
	WORD $0x6E30D610 // FADDP V16.4S, V16.4S, V16.4S
	WORD $0x6E30D610 // FADDP V16.4S, V16.4S, V16.4S
	FMOVS F16, ret+40(FP)
	RET

// func dequantQ8BlocksNeon(dst *float32, raw *byte, scales *float32, indexes *byte, blocks int)
TEXT ·dequantQ8BlocksNeon(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD raw+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD indexes+24(FP), R3
	MOVD blocks+32(FP), R7
	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
decode_block:
	MOVHU (R1), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V28.S4]
	ADD $2, R1, R5
	VLD1 (R5), [V0.B16, V1.B16]
	DEQUANT_Q8(V0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	DEQUANT_Q8(V1)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	ADD $34, R1, R1
	SUBS $1, R7, R7
	BNE decode_block
	RET

#define DEQUANT_Q8_SECOND(SRC) \
	VTBL V24.B16, [SRC.B16], V4.B16; \
	VTBL V25.B16, [SRC.B16], V5.B16; \
	VTBL V26.B16, [SRC.B16], V6.B16; \
	VTBL V27.B16, [SRC.B16], V7.B16; \
	WORD $0x4f28e484 /* SCVTF V4.4S, V4.4S, #24 */; \
	WORD $0x4f28e4a5 /* SCVTF V5.4S, V5.4S, #24 */; \
	WORD $0x4f28e4c6 /* SCVTF V6.4S, V6.4S, #24 */; \
	WORD $0x4f28e4e7 /* SCVTF V7.4S, V7.4S, #24 */; \
	WORD $0x6e3ddc84 /* FMUL V4.4S, V4.4S, V29.4S */; \
	WORD $0x6e3ddca5 /* FMUL V5.4S, V5.4S, V29.4S */; \
	WORD $0x6e3ddcc6 /* FMUL V6.4S, V6.4S, V29.4S */; \
	WORD $0x6e3ddce7 /* FMUL V7.4S, V7.4S, V29.4S */

// V16 and V17 each accumulate one weight row, with one lane per input.
// The two FP32 operands have an exact FP64 product, so FMLA preserves the
// scalar rounding while adding in the original feature order.
#define DOT_Q8_TILE4(LO0, HI0, LO1, HI1) \
	WORD LO0; WORD LO1; \
	VLD1.P 32(R0), [V20.D2, V21.D2]; \
	WORD $0x4fcc1290; /* FMLA V16.2D, V20.2D, V12.D[0] */ \
	WORD $0x4fcd1291; /* FMLA V17.2D, V20.2D, V13.D[0] */ \
	WORD $0x4fcc1ab0; /* FMLA V16.2D, V21.2D, V12.D[1] */ \
	WORD $0x4fcd1ab1; \
	WORD HI0; WORD HI1; \
	VLD1.P 32(R0), [V20.D2, V21.D2]; \
	WORD $0x4fcc1290; /* FMLA V16.2D, V20.2D, V12.D[0] */ \
	WORD $0x4fcd1291; /* FMLA V17.2D, V20.2D, V13.D[0] */ \
	WORD $0x4fcc1ab0; /* FMLA V16.2D, V21.2D, V12.D[1] */ \
	WORD $0x4fcd1ab1

// FCVTL then FCVTL2 widen the low and high halves of each weight vector.
#define DOT_Q8_TILE16(A, B) \
	DEQUANT_Q8(A); DEQUANT_Q8_SECOND(B); \
	DOT_Q8_TILE4($0x0e61790c, $0x4e61790c, $0x0e61788d, $0x4e61788d); \
	DOT_Q8_TILE4($0x0e61792c, $0x4e61792c, $0x0e6178ad, $0x4e6178ad); \
	DOT_Q8_TILE4($0x0e61794c, $0x4e61794c, $0x0e6178cd, $0x4e6178cd); \
	DOT_Q8_TILE4($0x0e61796c, $0x4e61796c, $0x0e6178ed, $0x4e6178ed)

// func dotQ8TileExactNeon(x *float64, raw0, raw1 *byte, f16 *float32, indexes *byte, blocks int) (a, b, c, d float32)
TEXT ·dotQ8TileExactNeon(SB), NOSPLIT, $0-64
	MOVD x+0(FP), R0
	MOVD raw0+8(FP), R1
	MOVD raw1+16(FP), R8
	MOVD f16+24(FP), R2
	MOVD indexes+32(FP), R3
	MOVD blocks+40(FP), R7
	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
exact_tile_block:
	MOVHU (R1), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V28.S4]
	ADD $2, R1, R5
	VLD1 (R5), [V0.B16, V1.B16]
	MOVHU (R8), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V29.S4]
	ADD $2, R8, R5
	VLD1 (R5), [V2.B16, V3.B16]
	DOT_Q8_TILE16(V0, V2)
	DOT_Q8_TILE16(V1, V3)
	ADD $34, R1, R1
	ADD $34, R8, R8
	SUBS $1, R7, R7
	BNE exact_tile_block
	WORD $0x0e616a0c // FCVTN V12.2S, V16.2D
	WORD $0x0e616a2d // FCVTN V13.2S, V17.2D
	MOVD $a+48(FP), R6
	VST1 [V12.S2, V13.S2], (R6)
	RET
