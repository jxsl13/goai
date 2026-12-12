//go:build !goexperiment.simd

#include "textflag.h"

// Constants from the ARM64 math.Exp reduction and polynomial.
DATA ·swigluConstants+0(SB)/8, $1.44269504088896338700e+00  // log2(e)
DATA ·swigluConstants+8(SB)/8, $6.93147180369123816490e-01  // ln(2), high
DATA ·swigluConstants+16(SB)/8, $1.90821492927058770002e-10 // ln(2), low
DATA ·swigluConstants+24(SB)/8, $4.13813679705723846039e-08
DATA ·swigluConstants+32(SB)/8, $-1.65339022054652515390e-06
DATA ·swigluConstants+40(SB)/8, $6.61375632143793436117e-05
DATA ·swigluConstants+48(SB)/8, $-2.77777777770155933842e-03
DATA ·swigluConstants+56(SB)/8, $1.66666666666666657415e-01
DATA ·swigluConstants+64(SB)/8, $0x3e30000000000000 // near zero: 2^-28
DATA ·swigluConstants+72(SB)/8, $0.5
DATA ·swigluConstants+80(SB)/8, $0x7fffffffffffffff // magnitude bits
DATA ·swigluConstants+88(SB)/8, $2.0
DATA ·swigluConstants+96(SB)/8, $1.0
GLOBL ·swigluConstants(SB), RODATA|NOPTR, $104

// Apply x/(1+exp(-x)) to a pair of widened F32 gates in Vx. Registers V23
// through V29 are scratch. Reproduce the stdlib's signed nearest-integer
// reduction, Horner FMA sequence, normal exponent adjustment and near-zero
// repair, in that order. The range check keeps the exponent adjustment normal.
#define SILU_PAIR(x) \
	VFNEG x.D2, V23.D2; \
	VMOV V18.B16, V24.B16; \
	VBSL V23.B16, V17.B16, V24.B16; \
	VFMLS x.D2, V0.D2, V24.D2; \
	VFCVTZS V24.D2, V24.D2; \
	VSCVTF V24.D2, V25.D2; \
	VFMLS V25.D2, V1.D2, V23.D2; \
	VFMUL V2.D2, V25.D2, V25.D2; \
	VFSUB V25.D2, V23.D2, V26.D2; \
	VFMUL V26.D2, V26.D2, V27.D2; \
	VMOV V4.B16, V28.B16; \
	VFMLA V27.D2, V3.D2, V28.D2; \
	VMOV V5.B16, V29.B16; \
	VFMLA V27.D2, V28.D2, V29.D2; \
	VMOV V6.B16, V28.B16; \
	VFMLA V27.D2, V29.D2, V28.D2; \
	VMOV V7.B16, V29.B16; \
	VFMLA V27.D2, V28.D2, V29.D2; \
	VMOV V26.B16, V28.B16; \
	VFMLS V27.D2, V29.D2, V28.D2; \
	VFMUL V28.D2, V26.D2, V26.D2; \
	VFSUB V28.D2, V19.D2, V27.D2; \
	VFDIV V27.D2, V26.D2, V26.D2; \
	VFSUB V26.D2, V25.D2, V25.D2; \
	VFSUB V25.D2, V23.D2, V23.D2; \
	VFADD V20.D2, V23.D2, V23.D2; \
	VSHL $52, V24.D2, V24.D2; \
	VADD V24.D2, V23.D2, V23.D2; \
	VFABS x.D2, V24.D2; \
	VFCMGT V24.D2, V16.D2, V24.D2; \
	VFSUB x.D2, V20.D2, V25.D2; \
	VBIT V24.B16, V25.B16, V23.B16; \
	VFADD V20.D2, V23.D2, V23.D2; \
	VFDIV V23.D2, x.D2, x.D2

TEXT ·fuseSwiGLUFourLanes(SB), NOSPLIT, $0-25
	MOVD gate+0(FP), R0
	MOVD up+8(FP), R1
	MOVD n+16(FP), R2
	CBZ R2, valid
	ADD R2<<2, R0, R2 // end of gate
	VMOVI $255, V0.B16
	MOVD $0x44160000, R3 // F32 bits of 600
	VDUP R3, V1.S4
	MOVD R0, R3

validate:
	VLD1.P 16(R3), [V2.S4]
	VFABS V2.S4, V2.S4
	VFCMGE V2.S4, V1.S4, V2.S4
	VAND V2.B16, V0.B16, V0.B16
	CMP R2, R3
	BLO validate
	VUMINV V0.S4, V0
	VMOV V0.S[0], R3
	CBZ R3, invalid

	MOVD $·swigluConstants(SB), R3
	VLD1R.P 8(R3), [V0.D2]
	VLD1R.P 8(R3), [V1.D2]
	VLD1R.P 8(R3), [V2.D2]
	VLD1R.P 8(R3), [V3.D2]
	VLD1R.P 8(R3), [V4.D2]
	VLD1R.P 8(R3), [V5.D2]
	VLD1R.P 8(R3), [V6.D2]
	VLD1R.P 8(R3), [V7.D2]
	VLD1R.P 8(R3), [V16.D2]
	VLD1R.P 8(R3), [V17.D2]
	VLD1R.P 8(R3), [V18.D2]
	VLD1R.P 8(R3), [V19.D2]
	VLD1R (R3), [V20.D2]

fuse:
	VLD1 (R0), [V21.S4]
	VFCVTL V21.S2, V22.D2
	SILU_PAIR(V22)
	VFCVTL2 V21.S4, V21.D2
	SILU_PAIR(V21)
	// Narrow SiLU first, then multiply in F32 as in the portable fuser.
	VFCVTN V22.D2, V22.S2
	VFCVTN2 V21.D2, V22.S4
	VLD1.P 16(R1), [V23.S4]
	VFMUL V22.S4, V23.S4, V21.S4
	VST1.P [V21.S4], 16(R0)
	CMP R2, R0
	BLO fuse
valid:
	MOVD $1, R3
	MOVBU R3, ret+24(FP)
	RET
invalid:
	MOVBU ZR, ret+24(FP)
	RET
