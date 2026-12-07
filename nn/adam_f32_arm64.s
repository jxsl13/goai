#include "textflag.h"

#define ADAM_FMUL(dst, lhs, rhs) WORD $(0x6e20dc00 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FADD(dst, lhs, rhs) WORD $(0x4e20d400 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FDIV(dst, lhs, rhs) WORD $(0x6e20fc00 | (rhs)<<16 | (lhs)<<5 | (dst))
#define ADAM_FCMEQ_SELF(dst, value) WORD $(0x4e20e400 | (value)<<16 | (value)<<5 | (dst))
#define LOAD_ADAM_RATE(OFF, REG, VEC) FMOVS OFF(R4), REG; VDUP VEC.S[0], VEC.S4

// Mirror the scalar ARM64 contractions: the new gradient term is fused
// into the first moment, and the old moment is fused into the second.
TEXT ·adamF32StepNEON(SB), NOSPLIT, $0-56
	MOVD p+0(FP), R0
	MOVD grad+8(FP), R1
	MOVD m+16(FP), R2
	MOVD v+24(FP), R3
	MOVD rates+32(FP), R4
	MOVD n+40(FP), R5
	LOAD_ADAM_RATE(0, F16, V16)  // beta1
	LOAD_ADAM_RATE(4, F17, V17)  // beta2
	LOAD_ADAM_RATE(8, F18, V18)  // 1-beta1
	LOAD_ADAM_RATE(12, F19, V19) // 1-beta2
	LOAD_ADAM_RATE(16, F20, V20) // inverse correction 1
	LOAD_ADAM_RATE(20, F21, V21) // inverse correction 2
	LOAD_ADAM_RATE(24, F22, V22) // learning rate
	LOAD_ADAM_RATE(28, F23, V23) // epsilon
	LOAD_ADAM_RATE(32, F24, V24) // decay
	MOVD ZR, R6

adam4:
	VLD1.P 16(R1), [V0.S4]
	VLD1 (R2), [V1.S4]
	VLD1 (R3), [V2.S4]
	VLD1 (R0), [V3.S4]
	ADAM_FMUL(1, 1, 16)
	VFMLA V0.S4, V18.S4, V1.S4
	ADAM_FMUL(4, 0, 19)
	ADAM_FMUL(4, 4, 0)
	VFMLA V2.S4, V17.S4, V4.S4
	ADAM_FMUL(5, 1, 20)
	ADAM_FMUL(5, 5, 22)
	ADAM_FMUL(6, 4, 21)
	WORD $0x6ea1f8c6 // FSQRT V6.4S, V6.4S
	ADAM_FADD(6, 6, 23)
	ADAM_FDIV(7, 5, 6)
	WORD $0x6ea0f8e7 // FNEG V7.4S, V7.4S
	VFMLA V3.S4, V24.S4, V7.S4

	// Replay exceptional lanes with the scalar kernel to preserve NaN payloads.
	ADAM_FCMEQ_SELF(8, 1)
	ADAM_FCMEQ_SELF(9, 4)
	ADAM_FCMEQ_SELF(10, 7)
	VAND V9.B16, V8.B16, V8.B16
	VAND V10.B16, V8.B16, V8.B16
	WORD $0x6e31a908 // UMINV B8, V8.16B
	VMOV V8.B[0], R7
	CBZ R7, adam_done

	VST1.P [V1.S4], 16(R2)
	VST1.P [V4.S4], 16(R3)
	VST1.P [V7.S4], 16(R0)
	ADD $4, R6, R6
	CMP R5, R6
	BLT adam4

adam_done:
	MOVD R6, done+48(FP)
	RET
