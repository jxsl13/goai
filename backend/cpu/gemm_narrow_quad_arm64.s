#include "textflag.h"

// FMLA Vout.2D, Vdata.2D, Vcoeff.D[lane].
#define QUAD_FMLA(out, data, coeff, lane) WORD $(0x4fc01000 | (coeff)<<16 | (data)<<5 | (out) | (lane)<<11)

#define LOAD_QUAD_F32 \
	VLD1 (R7), [V20.S4, V21.S4]; \
	VLD1 (R8), [V22.S4]; \
	VFCVTL V20.S2, V24.D2; \
	VFCVTL2 V20.S4, V25.D2; \
	VFCVTL V21.S2, V26.D2; \
	VFCVTL2 V21.S4, V27.D2; \
	VFCVTL V22.S2, V28.D2; \
	VFCVTL2 V22.S4, V29.D2

#define LOAD_QUAD_F64 \
	VLD1 (R7), [V24.D2, V25.D2, V26.D2, V27.D2]; \
	VLD1 (R8), [V28.D2, V29.D2]

#define STORE_QUAD_F32 \
	VFCVTN V0.D2, V16.S2; \
	VFCVTN2 V4.D2, V16.S4; \
	VFCVTN V1.D2, V17.S2; \
	VFCVTN2 V5.D2, V17.S4; \
	VFCVTN V2.D2, V18.S2; \
	VFCVTN2 V6.D2, V18.S4; \
	VFCVTN V3.D2, V19.S2; \
	VFCVTN2 V7.D2, V19.S4; \
	VST4.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R2); \
	VFCVTN V8.D2, V16.S2; \
	VFCVTN2 V12.D2, V16.S4; \
	VFCVTN V9.D2, V17.S2; \
	VFCVTN2 V13.D2, V17.S4; \
	VFCVTN V10.D2, V18.S2; \
	VFCVTN2 V14.D2, V18.S4; \
	VFCVTN V11.D2, V19.S2; \
	VFCVTN2 V15.D2, V19.S4; \
	VST4.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R2)

#define STORE_QUAD_F64 \
	VST4.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R2); \
	VST4.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R2); \
	VST4.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R2); \
	VST4.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R2)

// Eight output rows, four columns. A is loaded once per feature.
// Accumulators keep feature order and stores interleave the four columns.

#define LEFT_TRANSPOSED_QUAD(LOAD, STORE, STEP) \
	quad_rows: \
	MOVD R0, R7; \
	MOVD R1, R8; \
	MOVD R3, R9; \
	VMOVI $0, V0.B16; VMOVI $0, V1.B16; \
	VMOVI $0, V2.B16; VMOVI $0, V3.B16; \
	VMOVI $0, V4.B16; VMOVI $0, V5.B16; \
	VMOVI $0, V6.B16; VMOVI $0, V7.B16; \
	VMOVI $0, V8.B16; VMOVI $0, V9.B16; \
	VMOVI $0, V10.B16; VMOVI $0, V11.B16; \
	VMOVI $0, V12.B16; VMOVI $0, V13.B16; \
	VMOVI $0, V14.B16; VMOVI $0, V15.B16; \
	quad_features: \
	LOAD; \
	QUAD_FMLA(0, 24, 28, 0); \
	QUAD_FMLA(1, 24, 28, 1); \
	QUAD_FMLA(2, 24, 29, 0); \
	QUAD_FMLA(3, 24, 29, 1); \
	QUAD_FMLA(4, 25, 28, 0); \
	QUAD_FMLA(5, 25, 28, 1); \
	QUAD_FMLA(6, 25, 29, 0); \
	QUAD_FMLA(7, 25, 29, 1); \
	QUAD_FMLA(8, 26, 28, 0); \
	QUAD_FMLA(9, 26, 28, 1); \
	QUAD_FMLA(10, 26, 29, 0); \
	QUAD_FMLA(11, 26, 29, 1); \
	QUAD_FMLA(12, 27, 28, 0); \
	QUAD_FMLA(13, 27, 28, 1); \
	QUAD_FMLA(14, 27, 29, 0); \
	QUAD_FMLA(15, 27, 29, 1); \
	ADD R4, R7, R7; \
	ADD R5, R8, R8; \
	SUBS $1, R9, R9; \
	BNE quad_features; \
	STORE; \
	ADD STEP, R0, R0; \
	SUBS $8, R6, R6; \
	BNE quad_rows; \
	RET

TEXT ·gemmLeftTransposedQuadF32NEON(SB), NOSPLIT, $0-56
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD out+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	MOVD ldb+40(FP), R5
	MOVD rows+48(FP), R6
	LSL $2, R4, R4
	LSL $2, R5, R5
	LEFT_TRANSPOSED_QUAD(LOAD_QUAD_F32, STORE_QUAD_F32, $32)

TEXT ·gemmLeftTransposedQuadF64NEON(SB), NOSPLIT, $0-56
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD out+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	MOVD ldb+40(FP), R5
	MOVD rows+48(FP), R6
	LSL $3, R4, R4
	LSL $3, R5, R5
	LEFT_TRANSPOSED_QUAD(LOAD_QUAD_F64, STORE_QUAD_F64, $64)
