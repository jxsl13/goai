#include "textflag.h"

// Load eight values, widening FP32 inputs exactly. R0 and R2 advance
// only after a successful tile so scalar replay sees untouched inputs.
#define WIDEN(A, B, C, D) \
	VFCVTL V28.S2, A.D2; VFCVTL2 V28.S4, B.D2; \
	VFCVTL V29.S2, C.D2; VFCVTL2 V29.S4, D.D2
#define INPUT32 VLD1.P 32(R1), [V28.S4, V29.S4]; WIDEN(V0, V1, V2, V3)
#define INPUT64 VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
#define PARAM32 VLD1 (R0), [V28.S4, V29.S4]; WIDEN(V12, V13, V14, V15)
#define PARAM64 VLD1 (R0), [V12.D2, V13.D2, V14.D2, V15.D2]
#define STORE32 \
	VFCVTN V12.D2, V28.S2; VFCVTN2 V13.D2, V28.S4; \
	VFCVTN V14.D2, V29.S2; VFCVTN2 V15.D2, V29.S4; \
	VST1.P [V28.S4, V29.S4], 32(R0)
#define STORE64 VST1.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R0)

// FCMEQ with self detects NaNs. Replay the entire tile before storing
// either output to preserve scalar payload selection.
#define CHECK_SELF(D, S) WORD $(0x4e60e400 | (S)<<16 | (S)<<5 | (D))
#define CHECK_TILE(S0, S1, S2, S3) \
	CHECK_SELF(24, S0); CHECK_SELF(25, S1); CHECK_SELF(26, S2); CHECK_SELF(27, S3); \
	VAND V25.B16, V24.B16, V24.B16; VAND V27.B16, V26.B16, V26.B16; \
	VAND V26.B16, V24.B16, V24.B16; \
	WORD $0x6e31ab18; /* UMINV B24, V24.16B */ \
	VMOV V24.B[0], R7; CBZ R7, done

// Round beta*m before adding the gradient. Keep the final subtraction
// fused with the learning rate, as in the original ARM64 update.
#define MOMENT(G, M, H) \
	VFMUL V16.D2, M.D2, M.D2; VFMLA G.D2, V17.D2, M.D2; \
	VFMUL V18.D2, H.D2, H.D2; VFMAX V19.D2, H.D2, H.D2; \
	VFDIV H.D2, M.D2, H.D2
#define APPLY(P, H) \
	VFMUL V20.D2, P.D2, P.D2; VFMIN V22.D2, H.D2, H.D2; \
	VFMAX V23.D2, H.D2, H.D2; VFMLS H.D2, V21.D2, P.D2
#define STEP(INPUT, PARAM, STORE) \
	MOVD p+0(FP), R0; MOVD grad+8(FP), R1; MOVD m+16(FP), R2; MOVD h+24(FP), R3; \
	MOVD n+32(FP), R4; MOVD ZR, R5; \
	FMOVD beta+40(FP), F16; VDUP V16.D[0], V16.D2; \
	FMOVD oneMinus+48(FP), F17; VDUP V17.D[0], V17.D2; \
	FMOVD gamma+56(FP), F18; VDUP V18.D[0], V18.D2; \
	FMOVD eps+64(FP), F19; VDUP V19.D[0], V19.D2; \
	FMOVD decay+72(FP), F20; VDUP V20.D[0], V20.D2; \
	FMOVD lr+80(FP), F21; VDUP V21.D[0], V21.D2; \
	FMOVD $1.0, F22; VDUP V22.D[0], V22.D2; FMOVD $-1.0, F23; VDUP V23.D[0], V23.D2; \
	loop: \
	INPUT; VLD1 (R2), [V4.D2, V5.D2, V6.D2, V7.D2]; \
	VLD1.P 64(R3), [V8.D2, V9.D2, V10.D2, V11.D2]; \
	MOMENT(V0, V4, V8); MOMENT(V1, V5, V9); MOMENT(V2, V6, V10); MOMENT(V3, V7, V11); \
	PARAM; APPLY(V12, V8); APPLY(V13, V9); APPLY(V14, V10); APPLY(V15, V11); \
	CHECK_TILE(12, 13, 14, 15); \
	STORE; VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R2); \
	ADD $8, R5, R5; CMP R4, R5; BLT loop; \
	done: MOVD R5, done+88(FP); RET

// The curvature update rounds the estimate contribution first.
#define EMA(INPUT) \
	MOVD state+0(FP), R0; MOVD estimate+8(FP), R1; MOVD n+16(FP), R4; MOVD ZR, R5; \
	FMOVD beta+24(FP), F16; VDUP V16.D[0], V16.D2; \
	FMOVD oneMinus+32(FP), F17; VDUP V17.D[0], V17.D2; \
	loop: \
	INPUT; VLD1 (R0), [V4.D2, V5.D2, V6.D2, V7.D2]; \
	VFMUL V17.D2, V0.D2, V0.D2; VFMUL V17.D2, V1.D2, V1.D2; \
	VFMUL V17.D2, V2.D2, V2.D2; VFMUL V17.D2, V3.D2, V3.D2; \
	VFMLA V4.D2, V16.D2, V0.D2; VFMLA V5.D2, V16.D2, V1.D2; \
	VFMLA V6.D2, V16.D2, V2.D2; VFMLA V7.D2, V16.D2, V3.D2; \
	CHECK_TILE(0, 1, 2, 3); VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0); \
	ADD $8, R5, R5; CMP R4, R5; BLT loop; \
	done: MOVD R5, done+40(FP); RET

TEXT ·sophia32NEON(SB), NOSPLIT, $0-96
	STEP(INPUT32, PARAM32, STORE32)

TEXT ·sophia64NEON(SB), NOSPLIT, $0-96
	STEP(INPUT64, PARAM64, STORE64)

TEXT ·sophiaEMA32NEON(SB), NOSPLIT, $0-48
	EMA(INPUT32)

TEXT ·sophiaEMA64NEON(SB), NOSPLIT, $0-48
	EMA(INPUT64)
