#include "textflag.h"

#define NORM_FSUB(dst, lhs, rhs) WORD $(0x4ee0d400 | (rhs)<<16 | (lhs)<<5 | (dst))
#define NORM_FMUL(dst, lhs, rhs) WORD $(0x6e60dc00 | (rhs)<<16 | (lhs)<<5 | (dst))
#define NORM_FADD(dst, lhs, rhs) WORD $(0x4e60d400 | (rhs)<<16 | (lhs)<<5 | (dst))

#define NORM_LOAD_XG 	VLD1.P 16(R0), [V0.S4]; VLD1.P 16(R1), [V1.S4]; 	VFCVTL V0.S2, V4.D2; VFCVTL2 V0.S4, V5.D2; 	VFCVTL V1.S2, V6.D2; VFCVTL2 V1.S4, V7.D2

#define NORM_STORE_F32(LO, HI) 	VFCVTN LO.D2, V0.S2; VFCVTN2 HI.D2, V0.S4; 	VST1.P [V0.S4], 16(R3)

TEXT ·rmsNormNormalizeExactF32NEON(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD gamma+8(FP), R1
	MOVD out+16(FP), R3
	MOVD count+24(FP), R4
	FMOVD inv+32(FP), F17
	VDUP V17.D[0], V17.D2
rms_exact4:
	NORM_LOAD_XG
	NORM_FMUL(4, 4, 17)
	NORM_FMUL(5, 5, 17)
	NORM_FMUL(4, 4, 6)
	NORM_FMUL(5, 5, 7)
	NORM_STORE_F32(V4, V5)
	SUBS $4, R4, R4
	BNE rms_exact4
	RET

TEXT ·layerNormNormalizeExactF32NEON(SB), NOSPLIT, $0-56
	MOVD x+0(FP), R0
	MOVD gamma+8(FP), R1
	MOVD beta+16(FP), R2
	MOVD out+24(FP), R3
	MOVD count+32(FP), R4
	FMOVD mean+40(FP), F16
	FMOVD inv+48(FP), F17
	VDUP V16.D[0], V16.D2
	VDUP V17.D[0], V17.D2
layer_exact4:
	NORM_LOAD_XG
	VLD1.P 16(R2), [V2.S4]
	VFCVTL V2.S2, V8.D2
	VFCVTL2 V2.S4, V9.D2
	NORM_FSUB(4, 4, 16)
	NORM_FSUB(5, 5, 16)
	NORM_FMUL(4, 4, 17)
	NORM_FMUL(5, 5, 17)
	VFMLA V4.D2, V6.D2, V8.D2
	VFMLA V5.D2, V7.D2, V9.D2
	NORM_STORE_F32(V8, V9)
	SUBS $4, R4, R4
	BNE layer_exact4
	RET

#define NORM_ADD_STATS NORM_FADD(8, 8, 4); NORM_FADD(9, 9, 5)
#define NORM_SQUARE_STATS VFMLA V4.D2, V4.D2, V8.D2; VFMLA V5.D2, V5.D2, V9.D2
#define NORM_VAR_STATS NORM_FSUB(4, 4, 16); NORM_FSUB(5, 5, 16); NORM_SQUARE_STATS

// Lane pairs are the same four independent chains as the scalar reduction.
// Fold them as (s0 + s1) + (s2 + s3).
#define NORM_STATS_LOOP(UPDATE, RETOFF) 	VMOVI $0, V8.B16; VMOVI $0, V9.B16; 	stats4: 	VLD1.P 16(R0), [V0.S4]; 	VFCVTL V0.S2, V4.D2; VFCVTL2 V0.S4, V5.D2; 	UPDATE; 	SUBS $4, R1, R1; BNE stats4; 	WORD $0x6E69D50A; /* FADDP V10.2D, V8.2D, V9.2D */ 	VDUP V10.D[1], V11.D2; 	FADDD F11, F10, F10; 	FMOVD F10, sum+RETOFF(FP); 	RET

TEXT ·normSumF32NEON(SB), NOSPLIT, $0-24
	MOVD x+0(FP), R0
	MOVD count+8(FP), R1
	NORM_STATS_LOOP(NORM_ADD_STATS, 16)

TEXT ·normSumSqF32NEON(SB), NOSPLIT, $0-24
	MOVD x+0(FP), R0
	MOVD count+8(FP), R1
	NORM_STATS_LOOP(NORM_SQUARE_STATS, 16)

TEXT ·normVarSumF32NEON(SB), NOSPLIT, $0-32
	MOVD x+0(FP), R0
	MOVD count+8(FP), R1
	FMOVD mean+16(FP), F16
	VDUP V16.D[0], V16.D2
	NORM_STATS_LOOP(NORM_VAR_STATS, 24)
