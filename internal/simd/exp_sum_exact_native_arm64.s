// Based on math/exp_arm64.s from the Go standard library.
// Copyright 2017 The Go Authors. All rights reserved. See LICENSE-Go.

#include "textflag.h"

DATA expSumExactConsts<>+0(SB)/8, $0x3ff71547652b82fe // log2(e)
DATA expSumExactConsts<>+8(SB)/8, $0x3ff71547652b82fe
DATA expSumExactConsts<>+16(SB)/8, $0x3fe62e42fee00000 // ln(2) high
DATA expSumExactConsts<>+24(SB)/8, $0x3fe62e42fee00000
DATA expSumExactConsts<>+32(SB)/8, $0x3dea39ef35793c76 // ln(2) low
DATA expSumExactConsts<>+40(SB)/8, $0x3dea39ef35793c76
DATA expSumExactConsts<>+48(SB)/8, $0x3e66376972bea4d0 // p5
DATA expSumExactConsts<>+56(SB)/8, $0x3e66376972bea4d0
DATA expSumExactConsts<>+64(SB)/8, $0xbebbbd41c5d26bf1 // p4
DATA expSumExactConsts<>+72(SB)/8, $0xbebbbd41c5d26bf1
DATA expSumExactConsts<>+80(SB)/8, $0x3f11566aaf25de2c // p3
DATA expSumExactConsts<>+88(SB)/8, $0x3f11566aaf25de2c
DATA expSumExactConsts<>+96(SB)/8, $0xbf66c16c16bebd93 // p2
DATA expSumExactConsts<>+104(SB)/8, $0xbf66c16c16bebd93
DATA expSumExactConsts<>+112(SB)/8, $0x3fc5555555555555 // p1
DATA expSumExactConsts<>+120(SB)/8, $0x3fc5555555555555
DATA expSumExactConsts<>+128(SB)/8, $0x3ff0000000000000 // one
DATA expSumExactConsts<>+136(SB)/8, $0x3ff0000000000000
DATA expSumExactConsts<>+144(SB)/8, $0x4000000000000000 // two
DATA expSumExactConsts<>+152(SB)/8, $0x4000000000000000
DATA expSumExactConsts<>+160(SB)/8, $0xbe30000000000000 // near-zero cutoff
DATA expSumExactConsts<>+168(SB)/8, $0xbe30000000000000
DATA expSumExactConsts<>+176(SB)/8, $0xc085e00000000000 // lower cutoff
DATA expSumExactConsts<>+184(SB)/8, $0xc085e00000000000
DATA expSumExactConsts<>+192(SB)/8, $0xbfe0000000000000 // negative half
DATA expSumExactConsts<>+200(SB)/8, $0xbfe0000000000000
GLOBL expSumExactConsts<>(SB), RODATA|NOPTR, $208

#define LOAD_EXP_F64_EXACT_CONSTS \
	MOVD $expSumExactConsts<>(SB), R3; \
	VLD1.P 64(R3), [V16.D2, V17.D2, V18.D2, V19.D2]; \
	VLD1.P 64(R3), [V20.D2, V21.D2, V22.D2, V23.D2]; \
	VLD1.P 64(R3), [V24.D2, V25.D2, V26.D2, V27.D2]; \
	VLD1 (R3), [V29.D2]

// Evaluate Go math.Exp after the caller sets x in V0 and rounding bias in V3.
#define EXP_F64_EXACT_APPROX \
	WORD $0x4e70cc03; /* FMLA V3.2D, V0.2D, V16.2D */ \
	WORD $0x4ee1b864; /* FCVTZS V4.2D, V3.2D */ \
	WORD $0x4e61d883; /* SCVTF V3.2D, V4.2D */ \
	VMOV V0.B16, V5.B16; \
	WORD $0x4ef1cc65; /* FMLS V5.2D, V3.2D, V17.2D */ \
	WORD $0x6e72dc66; /* FMUL V6.2D, V3.2D, V18.2D */ \
	WORD $0x4ee6d4a7; /* FSUB V7.2D, V5.2D, V6.2D */ \
	WORD $0x6e67dce8; /* FMUL V8.2D, V7.2D, V7.2D */ \
	VMOV V20.B16, V9.B16; \
	WORD $0x4e73cd09; /* FMLA V9.2D, V8.2D, V19.2D */ \
	VMOV V21.B16, V10.B16; \
	WORD $0x4e69cd0a; /* FMLA V10.2D, V8.2D, V9.2D */ \
	VMOV V22.B16, V11.B16; \
	WORD $0x4e6acd0b; /* FMLA V11.2D, V8.2D, V10.2D */ \
	VMOV V23.B16, V12.B16; \
	WORD $0x4e6bcd0c; /* FMLA V12.2D, V8.2D, V11.2D */ \
	VMOV V7.B16, V13.B16; \
	WORD $0x4eeccd07; /* FMLS V7.2D, V8.2D, V12.2D */ \
	WORD $0x4ee7d729; /* FSUB V9.2D, V25.2D, V7.2D */ \
	WORD $0x6e6ddcea; /* FMUL V10.2D, V7.2D, V13.2D */ \
	WORD $0x6e69fd4a; /* FDIV V10.2D, V10.2D, V9.2D */ \
	WORD $0x4eead4ca; /* FSUB V10.2D, V6.2D, V10.2D */ \
	WORD $0x4ee5d54a; /* FSUB V10.2D, V10.2D, V5.2D */ \
	WORD $0x4eead70a; /* FSUB V10.2D, V24.2D, V10.2D */ \
	WORD $0x4f745484; /* SHL V4.2D, V4.2D, #52 */ \
	WORD $0x4ee4854a; /* ADD V10.2D, V10.2D, V4.2D */

#define LOAD_EXP_SUM_F64 VLD1.P 16(R1), [V0.D2]
#define LOAD_EXP_SUM_F32 VLD1.P 8(R1), [V0.S2]; VFCVTL V0.S2, V0.D2
#define LOAD_EXP_SUM_SCALED_F32 LOAD_EXP_SUM_F32; WORD $0x6e6fdc00 /* FMUL V0.2D, V0.2D, V15.2D */

// The token-log-probability path rounds the shift and the exponential
// to FP32 before widening them for the polynomial and sum respectively.
#define LOAD_EXP_ROUNDED_F32 VLD1.P 8(R1), [V0.S2]; WORD $0x0eafd400; /* FSUB V0.2S, V0.2S, V15.2S */ VFCVTL V0.S2, V0.D2
#define STORE_EXP_F64 CBZ R0, no_store; VST1.P [V1.D2], 16(R0); no_store:
#define STORE_EXP_ROUNDED_F32 VFCVTN V1.D2, V1.S2; CBZ R0, skip_store; VST1.P [V1.S2], 8(R0); skip_store: VFCVTL V1.S2, V1.D2

// k = trunc(x*log2(e)-0.5). Keep the scalar math.Exp's fused
// range reduction and rational polynomial in each lane.
#define SHIFT_EXP_F64 WORD $0x4efcd400 /* FSUB V0.2D, V0.2D, V28.2D */
// FP32 already subtracted the bias. exp(-700) and all smaller values
// round to +0 in FP32, including exp(-Inf) for a masked token. FMAX
// propagates NaN so the existing unordered-input fallback still runs.
#define CLAMP_EXP_ROUNDED_F32 VFMAX V27.D2, V0.D2, V0.D2
#define EXP_SUM_EXACT_LOOP(LOAD, SHIFT, STORE, SUMOFF, DONEOFF) \
	pair: \
	LOAD; \
	SHIFT; \
	WORD $0x6e7be401; /* FCMGE V1.2D, V0.2D, V27.2D */ \
	WORD $0x6ee0d802; /* FCMLE V2.2D, V0.2D, #0.0 */ \
	VAND V2.B16, V1.B16, V1.B16; \
	WORD $0x6e31a821; /* UMINV B1, V1.16B */ \
	VMOV V1.B[0], R6; \
	CBZ R6, done; \
	VMOV V29.B16, V3.B16; \
	EXP_F64_EXACT_APPROX; \
	WORD $0x6efae401; /* FCMGT V1.2D, V0.2D, V26.2D */ \
	WORD $0x4e60d700; /* FADD V0.2D, V24.2D, V0.2D */ \
	VBSL V10.B16, V0.B16, V1.B16; \
	STORE; \
	FADDD F1, F31, F31; \
	VMOV V1.D[1], R6; \
	FMOVD R6, F2; \
	FADDD F2, F31, F31; \
	ADD $2, R4, R4; \
	CMP R2, R4; \
	BLT pair; \
	done: \
	FMOVD F31, sum+SUMOFF(FP); \
	MOVD R4, done+DONEOFF(FP); \
	RET

// The caller passes an even length. Stop at the first pair outside the
// normal negative exp domain. Return its start and the ordered prefix sum.
TEXT ·expSumF64ExactNEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	FMOVD bias+24(FP), F28
	VDUP V28.D[0], V28.D2
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	FMOVD ZR, F31
	EXP_SUM_EXACT_LOOP(LOAD_EXP_SUM_F64, SHIFT_EXP_F64, STORE_EXP_F64, 32, 40)

TEXT ·expSumF32ExactNEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	FMOVD bias+24(FP), F28
	VDUP V28.D[0], V28.D2
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	FMOVD ZR, F31
	EXP_SUM_EXACT_LOOP(LOAD_EXP_SUM_F32, SHIFT_EXP_F64, STORE_EXP_F64, 32, 40)

// Keep the unrounded exponentials in V1 for the ordered FP64 sum.
#define STORE_EXP_SOFTMAX_F32 VFCVTN V1.D2, V2.S2; VST1.P [V2.S2], 8(R0)
TEXT ·expSumSoftmaxF32NEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	FMOVD bias+24(FP), F28
	VDUP V28.D[0], V28.D2
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	FMOVD ZR, F31
	EXP_SUM_EXACT_LOOP(LOAD_EXP_SUM_F32, SHIFT_EXP_F64, STORE_EXP_SOFTMAX_F32, 32, 40)

TEXT ·expSumF32ScaledExactNEON(SB), NOSPLIT, $0-48
	MOVD ZR, R0
	MOVD src+0(FP), R1
	MOVD length+8(FP), R2
	FMOVD scale+16(FP), F15
	VDUP V15.D[0], V15.D2
	FMOVD bias+24(FP), F28
	VDUP V28.D[0], V28.D2
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	FMOVD ZR, F31
	EXP_SUM_EXACT_LOOP(LOAD_EXP_SUM_SCALED_F32, SHIFT_EXP_F64, STORE_EXP_F64, 32, 40)

#define SIGNED_EXP_PAIR(stop) \
	WORD $0x4ee0f80e; /* FABS V14.2D, V0.2D */ \
	WORD $0x6e6ee761; /* FCMGE V1.2D, V27.2D, V14.2D */ \
	WORD $0x6e31a821; /* UMINV B1, V1.16B */ \
	VMOV V1.B[0], R6; \
	CBZ R6, stop; \
	WORD $0x4ee0e803; /* FCMLT V3.2D, V0.2D, #0.0 */ \
	VBSL V30.B16, V29.B16, V3.B16; \
	EXP_F64_EXACT_APPROX; \
	WORD $0x6eeee741; /* FCMGT V1.2D, V26.2D, V14.2D */ \
	WORD $0x4e60d700; /* FADD V0.2D, V24.2D, V0.2D */ \
	VBSL V10.B16, V0.B16, V1.B16;

#define SIGMOID_PAIR(stop) \
	WORD $0x4ee0e80f; /* FCMLT V15.2D, V0.2D, #0.0 */ \
	WORD $0x4ee0f800; /* FABS V0.2D, V0.2D */ \
	WORD $0x6ee0f800; /* FNEG V0.2D, V0.2D */ \
	WORD $0x6e7be401; /* FCMGE V1.2D, V0.2D, V27.2D */ \
	WORD $0x6e31a821; /* UMINV B1, V1.16B */ \
	VMOV V1.B[0], R6; \
	CBZ R6, stop; \
	VMOV V29.B16, V3.B16; \
	EXP_F64_EXACT_APPROX; \
	WORD $0x6efae401; /* FCMGT V1.2D, V0.2D, V26.2D */ \
	WORD $0x4e60d700; /* FADD V0.2D, V24.2D, V0.2D */ \
	VBSL V10.B16, V0.B16, V1.B16; \
	VBSL V24.B16, V1.B16, V15.B16; \
	WORD $0x4e61d702; /* FADD V2.2D, V24.2D, V1.2D */ \
	WORD $0x6e62fdef; /* FDIV V15.2D, V15.2D, V2.2D */

// Evaluate exp(scale*src[i]) for an even-length prefix of normal exponents.
// Return the start of the first pair left to the scalar implementation.
TEXT ·expScaledF64ExactNEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	FMOVD scale+24(FP), F28
	VDUP V28.D[0], V28.D2
	LOAD_EXP_F64_EXACT_CONSTS
	WORD $0x6ee0fb7b // FNEG V27.2D, V27.2D: positive magnitude cutoff
	WORD $0x6ee0fb5a // FNEG V26.2D, V26.2D: positive near-zero cutoff
	FMOVD $0.5, F30
	VDUP V30.D[0], V30.D2
	MOVD ZR, R4

scaled_pair:
	VLD1.P 16(R1), [V0.D2]
	WORD $0x6e7cdc00 // FMUL V0.2D, V0.2D, V28.2D
	SIGNED_EXP_PAIR(scaled_done)
	VST1.P [V1.D2], 16(R0)
	ADD $2, R4, R4
	CMP R2, R4
	BLT scaled_pair

scaled_done:
	MOVD R4, done+32(FP)
	RET


// Keep the stable sigmoid numerator and denominator in each lane.
TEXT ·sigmoidF64ExactNEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4

sigmoid_pair:
	VLD1.P 16(R1), [V0.D2]
	SIGMOID_PAIR(sigmoid_done)
	VST1.P [V15.D2], 16(R0)
	ADD $2, R4, R4
	CMP R2, R4
	BLT sigmoid_pair

sigmoid_done:
	MOVD R4, done+24(FP)
	RET

// The shift is already included in LOAD_EXP_ROUNDED_F32.
TEXT ·expSumRoundedF32NEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD length+16(FP), R2
	FMOVS bias+24(FP), F15
	VDUP V15.S[0], V15.S4
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	FMOVD ZR, F31
	EXP_SUM_EXACT_LOOP(LOAD_EXP_ROUNDED_F32, CLAMP_EXP_ROUNDED_F32, STORE_EXP_ROUNDED_F32, 32, 40)

// Widen FP32 input pairs and narrow once at the output, as in the
// scalar CPU kernels. A nil gradient selects the forward pass.
TEXT ·activationPairNEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD grad+16(FP), R7
	MOVD length+24(FP), R2
	MOVBU silu+32(FP), R8
	LOAD_EXP_F64_EXACT_CONSTS
	MOVD ZR, R4
	CBZ R8, logistic
	CBNZ R7, logistic
	WORD $0x6ee0fb7b // FNEG V27.2D, V27.2D
	WORD $0x6ee0fb5a // FNEG V26.2D, V26.2D
	FMOVD $0.5, F30
	VDUP V30.D[0], V30.D2
forward:
	VLD1.P 8(R1), [V0.S2]
	VFCVTL V0.S2, V28.D2
	WORD $0x6ee0fb80 // FNEG V0.2D, V28.2D
	SIGNED_EXP_PAIR(done)
	VFADD V1.D2, V24.D2, V2.D2
	VFDIV V2.D2, V28.D2, V15.D2
	VFCVTN V15.D2, V0.S2
	VST1.P [V0.S2], 8(R0)
	ADD $2, R4, R4
	CMP R2, R4
	BLT forward
	B done
logistic:
	VLD1.P 8(R1), [V0.S2]
	VFCVTL V0.S2, V0.D2
	VMOV V0.B16, V28.B16
	SIGMOID_PAIR(done)
	CBZ R7, store
	VLD1.P 8(R7), [V2.S2]
	VFCVTL V2.S2, V2.D2
	VFMUL V15.D2, V2.D2, V2.D2
	VFSUB V15.D2, V24.D2, V3.D2
	VMOV V2.B16, V15.B16
	CBZ R8, store
	VMOV V24.B16, V4.B16
	VFMLA V3.D2, V28.D2, V4.D2
	VFMUL V4.D2, V2.D2, V15.D2
store:
	VFCVTN V15.D2, V0.S2
	VST1.P [V0.S2], 8(R0)
	ADD $2, R4, R4
	CMP R2, R4
	BLT logistic
done:
	MOVD R4, done+40(FP)
	RET
