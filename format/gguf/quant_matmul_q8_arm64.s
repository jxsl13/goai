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

// Share the activation vectors while retaining each output's four original
// accumulation chains and writes each reduced pair to the output slice.
#define DOT_Q8_PAIR(A,B) \
	DEQUANT_Q8(A); DEQUANT_Q8_SECOND(B); \
	VLD1.P 64(R0), [V12.S4, V13.S4, V14.S4, V15.S4]; \
	VFMLA V8.S4, V12.S4, V16.S4; \
	VFMLA V9.S4, V13.S4, V17.S4; \
	VFMLA V10.S4, V14.S4, V18.S4; \
	VFMLA V11.S4, V15.S4, V19.S4; \
	VFMLA V4.S4, V12.S4, V20.S4; \
	VFMLA V5.S4, V13.S4, V21.S4; \
	VFMLA V6.S4, V14.S4, V22.S4; \
	VFMLA V7.S4, V15.S4, V23.S4

// func dotQ8PairsNeon(x *float32, raw *byte, out *float32, scales *float32, indexes *byte, blocks, rowBytes, pairs int)
TEXT ·dotQ8PairsNeon(SB), NOSPLIT, $0-64
	MOVD x+0(FP), R12
	MOVD raw+8(FP), R11
	MOVD out+16(FP), R15
	MOVD scales+24(FP), R2
	MOVD indexes+32(FP), R3
	MOVD blocks+40(FP), R8
	MOVD rowBytes+48(FP), R13
	MOVD pairs+56(FP), R14

	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
row_pair:
	MOVD R12, R0
	MOVD R11, R1
	ADD R13, R11, R9
	MOVD R8, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16

pair_block:
	MOVHU (R1), R4
	ADD R4<<2, R2, R4
	VLD1R (R4), [V28.S4]
	MOVHU (R9), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V29.S4]
	ADD $2, R1, R6
	ADD $2, R9, R10
	VLD1 (R6), [V0.B16, V1.B16]
	VLD1 (R10), [V2.B16, V3.B16]
	DOT_Q8_PAIR(V0,V2)
	DOT_Q8_PAIR(V1,V3)

	ADD $34, R1, R1
	ADD $34, R9, R9
	SUBS $1, R7, R7
	BNE pair_block

	WORD $0x4E31D610 // FADD V16.4S, V16.4S, V17.4S
	WORD $0x4E33D652 // FADD V18.4S, V18.4S, V19.4S
	WORD $0x4E32D610 // FADD V16.4S, V16.4S, V18.4S
	WORD $0x6E30D610 // FADDP V16.4S, V16.4S, V16.4S
	WORD $0x6E30D610 // FADDP V16.4S, V16.4S, V16.4S
	WORD $0x4E35D694 // FADD V20.4S, V20.4S, V21.4S
	WORD $0x4E37D6D6 // FADD V22.4S, V22.4S, V23.4S
	WORD $0x4E36D694 // FADD V20.4S, V20.4S, V22.4S
	WORD $0x6E34D694 // FADDP V20.4S, V20.4S, V20.4S
	WORD $0x6E34D694 // FADDP V20.4S, V20.4S, V20.4S
	FMOVS F16, (R15)
	FMOVS F20, 4(R15)
	ADD $8, R15, R15
	ADD R13<<1, R11, R11
	SUBS $1, R14, R14
	BNE row_pair
	RET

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

// Q5_0 encodes -16..15. A clear fifth bit needs four leading ones
// in the signed byte consumed by the Q8 widening sequence.
TEXT ·dequantQ50BlocksNeon(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD raw+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD indexes+24(FP), R3
	MOVD masks+32(FP), R4
	MOVD blocks+40(FP), R7
	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
	VLD1 (R4), [V16.B16, V17.B16, V18.B16]
	VMOVI $15, V19.B16
	VMOVI $240, V20.B16
	VMOVI $0, V21.B16
q50block:
	MOVHU (R1), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V28.S4]
	MOVWU 2(R1), R6
	VMOV R6, V0.S[0]
	ADD $6, R1, R5
	VLD1 (R5), [V1.B16]
	VTBL V16.B16, [V0.B16], V2.B16
	VTBL V17.B16, [V0.B16], V3.B16
	VAND V18.B16, V2.B16, V2.B16
	VAND V18.B16, V3.B16, V3.B16
	VCMEQ V21.B16, V2.B16, V2.B16
	VCMEQ V21.B16, V3.B16, V3.B16
	VAND V20.B16, V2.B16, V2.B16
	VAND V20.B16, V3.B16, V3.B16
	VAND V19.B16, V1.B16, V4.B16
	VUSHR $4, V1.B16, V5.B16
	VORR V2.B16, V4.B16, V4.B16
	VORR V3.B16, V5.B16, V5.B16
	DEQUANT_Q8(V4)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	DEQUANT_Q8(V5)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	ADD $22, R1, R1
	SUBS $1, R7, R7
	BNE q50block
	RET

// V0..V3 hold eight independent output columns. Zip adjacent rows
// before widening. Each lane accumulates feature i then i+1, so there
// is no horizontal reduction or change in the scalar f64 sum order.
TEXT ·orderedEightNeon(SB), NOSPLIT, $0-32
	MOVD x+0(FP), R0
	MOVD w+8(FP), R1
	MOVD out+16(FP), R2
	MOVD k+24(FP), R3
	ADD R3<<2, R1, R4
	ADD R3<<2, R4, R5
	ADD R3<<2, R5, R6
	ADD R3<<2, R6, R7
	ADD R3<<2, R7, R8
	ADD R3<<2, R8, R9
	ADD R3<<2, R9, R10
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
orderedPair:
	VLD1.P 8(R0), [V16.S2]
	WORD $0x0e617a10 // FCVTL V16.2D, V16.2S
	VLD1.P 8(R1), [V4.S2]
	VLD1.P 8(R4), [V5.S2]
	VLD1.P 8(R5), [V6.S2]
	VLD1.P 8(R6), [V7.S2]
	VLD1.P 8(R7), [V8.S2]
	VLD1.P 8(R8), [V9.S2]
	VLD1.P 8(R9), [V10.S2]
	VLD1.P 8(R10), [V11.S2]
	VZIP1 V5.S2, V4.S2, V12.S2
	VZIP2 V5.S2, V4.S2, V13.S2
	WORD $0x0e617984 // FCVTL V4.2D, V12.2S
	WORD $0x0e6179a5 // FCVTL V5.2D, V13.2S
	VZIP1 V7.S2, V6.S2, V12.S2
	VZIP2 V7.S2, V6.S2, V13.S2
	WORD $0x0e617986 // FCVTL V6.2D, V12.2S
	WORD $0x0e6179a7 // FCVTL V7.2D, V13.2S
	VZIP1 V9.S2, V8.S2, V12.S2
	VZIP2 V9.S2, V8.S2, V13.S2
	WORD $0x0e617988 // FCVTL V8.2D, V12.2S
	WORD $0x0e6179a9 // FCVTL V9.2D, V13.2S
	VZIP1 V11.S2, V10.S2, V12.S2
	VZIP2 V11.S2, V10.S2, V13.S2
	WORD $0x0e61798a // FCVTL V10.2D, V12.2S
	WORD $0x0e6179ab // FCVTL V11.2D, V13.2S
	WORD $0x4fd01080 // FMLA V0.2D, V4.2D, V16.D[0]
	WORD $0x4fd010c1 // FMLA V1.2D, V6.2D, V16.D[0]
	WORD $0x4fd01102 // FMLA V2.2D, V8.2D, V16.D[0]
	WORD $0x4fd01143 // FMLA V3.2D, V10.2D, V16.D[0]
	WORD $0x4fd018a0 // FMLA V0.2D, V5.2D, V16.D[1]
	WORD $0x4fd018e1 // FMLA V1.2D, V7.2D, V16.D[1]
	WORD $0x4fd01922 // FMLA V2.2D, V9.2D, V16.D[1]
	WORD $0x4fd01963 // FMLA V3.2D, V11.2D, V16.D[1]
	SUBS $2, R3, R3
	BNE orderedPair
	WORD $0x0e616800 // FCVTN V0.2S, V0.2D
	WORD $0x0e616821 // FCVTN V1.2S, V1.2D
	WORD $0x0e616842 // FCVTN V2.2S, V2.2D
	WORD $0x0e616863 // FCVTN V3.2S, V3.2D
	VST1 [V0.S2, V1.S2, V2.S2, V3.S2], (R2)
	RET

// Q4_0 stores features 0..15 in the low nibbles, then 16..31 in
// the high nibbles. Center both halves before signed Q8 widening.
TEXT ·dequantQ40BlocksNeon(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD raw+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD indexes+24(FP), R3
	MOVD blocks+32(FP), R7
	VLD1 (R3), [V24.B16, V25.B16, V26.B16, V27.B16]
	VMOVI $15, V19.B16
	VMOVI $8, V20.B16
q40block:
	MOVHU (R1), R5
	ADD R5<<2, R2, R5
	VLD1R (R5), [V28.S4]
	ADD $2, R1, R5
	VLD1 (R5), [V1.B16]
	VAND V19.B16, V1.B16, V4.B16
	VUSHR $4, V1.B16, V5.B16
	VSUB V20.B16, V4.B16, V4.B16
	VSUB V20.B16, V5.B16, V5.B16
	DEQUANT_Q8(V4)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	DEQUANT_Q8(V5)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	ADD $18, R1, R1
	SUBS $1, R7, R7
	BNE q40block
	RET
