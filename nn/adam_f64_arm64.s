#include "textflag.h"

#define ADAM_FMUL64(dst, lhs, rhs) WORD $(0x6e60dc00 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FADD64(dst, lhs, rhs) WORD $(0x4e60d400 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FDIV64(dst, lhs, rhs) WORD $(0x6e60fc00 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FCMEQ_SELF64(dst, value) WORD $(0x4e60e400 | (value)<<16 | (value)<<5 | (dst))
#define LOAD_ADAM_RATE64(OFF, REG, VEC) FMOVD OFF(R4), REG; VDUP VEC.D[0], VEC.D2

#define ADAM_ARGS64 	MOVD p+0(FP), R0; MOVD grad+8(FP), R1; MOVD m+16(FP), R2; MOVD v+24(FP), R3; 	MOVD rates+32(FP), R4; MOVD n+40(FP), R5; 	LOAD_ADAM_RATE64(0, F16, V16); 	LOAD_ADAM_RATE64(8, F17, V17); 	LOAD_ADAM_RATE64(16, F18, V18); 	LOAD_ADAM_RATE64(24, F19, V19); 	LOAD_ADAM_RATE64(32, F20, V20); 	LOAD_ADAM_RATE64(40, F21, V21); 	LOAD_ADAM_RATE64(48, F22, V22); 	LOAD_ADAM_RATE64(56, F23, V23); 	LOAD_ADAM_RATE64(64, F24, V24); 	MOVD ZR, R6

#define ADAM_LOAD64 VLD1.P 16(R1), [V0.D2]; VLD1 (R0), [V3.D2]
#define ADAM_LOAD32_WIDEN 	VLD1.P 8(R1), [V0.S2]; VLD1 (R0), [V3.S2]; 	VFCVTL V0.S2, V0.D2; VFCVTL V3.S2, V3.D2
#define ADAM_STORE64 VST1.P [V7.D2], 16(R0)
#define ADAM_STORE32_NARROW VFCVTN V7.D2, V7.S2; VST1.P [V7.S2], 8(R0)

// Keep Float64 moments and the scalar contractions for both kinds of
// parameter storage. Finish exceptional elements in the scalar fallback.
#define ADAM_NATIVE_M ADAM_FMUL64(1, 1, 16); VFMLA V0.D2, V18.D2, V1.D2
// Mixed storage historically uses the scalar accessor expression,
// which rounds (1-beta1)*g before the multiply-add on ARM64.
#define ADAM_MIXED_M ADAM_FMUL64(8, 0, 18); VFMLA V1.D2, V16.D2, V8.D2; VMOV V8.B16, V1.B16
#define ADAM_UPDATE64(LOAD, STORE, FIRST) \
	adam2: \
	LOAD; \
	VLD1 (R2), [V1.D2]; VLD1 (R3), [V2.D2]; \
	FIRST; \
	ADAM_FMUL64(4, 0, 19); ADAM_FMUL64(4, 4, 0); VFMLA V2.D2, V17.D2, V4.D2; \
	ADAM_FMUL64(5, 1, 20); ADAM_FMUL64(5, 5, 22); ADAM_FMUL64(6, 4, 21); \
	WORD $0x6ee1f8c6; /* FSQRT V6.2D, V6.2D */ \
	ADAM_FADD64(6, 6, 23); ADAM_FDIV64(7, 5, 6); \
	WORD $0x6ee0f8e7; /* FNEG V7.2D, V7.2D */ \
	VFMLA V3.D2, V24.D2, V7.D2; \
	ADAM_FCMEQ_SELF64(8, 1); ADAM_FCMEQ_SELF64(9, 4); ADAM_FCMEQ_SELF64(10, 7); \
	VAND V9.B16, V8.B16, V8.B16; VAND V10.B16, V8.B16, V8.B16; \
	WORD $0x6e31a908; /* UMINV B8, V8.16B */ \
	VMOV V8.B[0], R7; CBZ R7, adam_done; \
	VST1.P [V1.D2], 16(R2); VST1.P [V4.D2], 16(R3); STORE; \
	ADD $2, R6, R6; CMP R5, R6; BLT adam2; \
	adam_done: \
	MOVD R6, done+48(FP); \
	RET

TEXT ·adamF64StepNEON(SB), NOSPLIT, $0-56
	ADAM_ARGS64
	ADAM_UPDATE64(ADAM_LOAD64, ADAM_STORE64, ADAM_NATIVE_M)

TEXT ·adamF32F64StepNEON(SB), NOSPLIT, $0-56
	ADAM_ARGS64
	ADAM_UPDATE64(ADAM_LOAD32_WIDEN, ADAM_STORE32_NARROW, ADAM_NATIVE_M)

TEXT ·adamMixed64NEON(SB), NOSPLIT, $0-56
	ADAM_ARGS64
	ADAM_UPDATE64(ADAM_LOAD64, ADAM_STORE64, ADAM_MIXED_M)

TEXT ·adamMixed32NEON(SB), NOSPLIT, $0-56
	ADAM_ARGS64
	ADAM_UPDATE64(ADAM_LOAD32_WIDEN, ADAM_STORE32_NARROW, ADAM_MIXED_M)

// Two BF16 gradients occupy one 32-bit word. Shift their bit patterns
// into the high halves of FP32 lanes before the lossless FP64 widening.
#define ADAM_BF16_GRAD \
 MOVWU.P 4(R1), R7; FMOVS R7, F0; \
 WORD $0x2e613800; /* SHLL V0.4S, V0.4H, #16 */ \
 VFCVTL V0.S2, V0.D2
#define ADAM_BF16_LOAD64 ADAM_BF16_GRAD; VLD1 (R0), [V3.D2]

TEXT ·adamBF16Grad64NEON(SB), NOSPLIT, $0-56
 ADAM_ARGS64
 ADAM_UPDATE64(ADAM_BF16_LOAD64, ADAM_STORE64, ADAM_MIXED_M)
