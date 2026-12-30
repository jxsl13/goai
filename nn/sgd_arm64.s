#include "textflag.h"

#define SGD_FCMEQ_SELF(dst, value) WORD $(0x4e60e400 | (value)<<16 | (value)<<5 | (dst))

#define SGD_ARGS 	MOVD p+0(FP), R0; MOVD grad+8(FP), R1; MOVD velocity+16(FP), R2; MOVD n+24(FP), R3; 	FMOVD lr+32(FP), F16; FMOVD momentum+40(FP), F17; 	VDUP V16.D[0], V16.D2; VDUP V17.D[0], V17.D2; 	MOVD ZR, R4

#define SGD_LOAD64 VLD1 (R0), [V0.D2, V1.D2]; VLD1.P 32(R1), [V2.D2, V3.D2]
#define SGD_LOAD32 	VLD1 (R0), [V8.S4]; VLD1.P 16(R1), [V9.S4]; 	VFCVTL V8.S2, V0.D2; VFCVTL2 V8.S4, V1.D2; 	VFCVTL V9.S2, V2.D2; VFCVTL2 V9.S4, V3.D2
#define SGD_STORE64 VST1.P [V0.D2, V1.D2], 32(R0)
#define SGD_STORE32 	VFCVTN V0.D2, V8.S2; VFCVTN2 V1.D2, V8.S4; 	VST1.P [V8.S4], 16(R0)

// Keep Float64 arithmetic and both scalar contractions. Leave an exceptional
// block untouched so the scalar kernel handles its NaN payloads.
#define SGD_LOOP(LOAD, STORE) 	sgd4: 	LOAD; 	CBZ R2, sgd_parameter; 	VLD1 (R2), [V4.D2, V5.D2]; 	VFMLA V4.D2, V17.D2, V2.D2; VFMLA V5.D2, V17.D2, V3.D2; 	sgd_parameter: 	VFMLS V2.D2, V16.D2, V0.D2; VFMLS V3.D2, V16.D2, V1.D2; 	SGD_FCMEQ_SELF(6, 0); SGD_FCMEQ_SELF(7, 1); 	VAND V7.B16, V6.B16, V6.B16; 	WORD $0x6e31a8c6; /* UMINV B6, V6.16B */ 	VMOV V6.B[0], R5; CBZ R5, sgd_done; 	CBZ R2, sgd_store_parameter; 	VST1.P [V2.D2, V3.D2], 32(R2); 	sgd_store_parameter: 	STORE; 	ADD $4, R4, R4; CMP R3, R4; BLT sgd4; 	sgd_done: 	MOVD R4, done+48(FP); 	RET

TEXT ·sgdF64StepNEON(SB), NOSPLIT, $0-56
	SGD_ARGS
	SGD_LOOP(SGD_LOAD64, SGD_STORE64)

TEXT ·sgdF32StepNEON(SB), NOSPLIT, $0-56
	SGD_ARGS
	SGD_LOOP(SGD_LOAD32, SGD_STORE32)

// Four BF16 gradients widened directly from storage.
#define SGD_BF16_GRAD \
 VLD1.P 8(R1), [V9.H4]; \
 WORD $0x2e613929; /* SHLL V9.4S, V9.4H, #16 */ \
 VFCVTL V9.S2, V2.D2; VFCVTL2 V9.S4, V3.D2
#define SGD_BF16_LOAD32 SGD_BF16_GRAD; VLD1 (R0), [V8.S4]; VFCVTL V8.S2, V0.D2; VFCVTL2 V8.S4, V1.D2
#define SGD_BF16_LOAD64 SGD_BF16_GRAD; VLD1 (R0), [V0.D2,V1.D2]

TEXT ·sgdBF16Grad32NEON(SB), NOSPLIT, $0-56
 SGD_ARGS
 SGD_LOOP(SGD_BF16_LOAD32, SGD_STORE32)

TEXT ·sgdBF16Grad64NEON(SB), NOSPLIT, $0-56
 SGD_ARGS
 SGD_LOOP(SGD_BF16_LOAD64, SGD_STORE64)
