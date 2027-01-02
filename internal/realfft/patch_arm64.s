//go:build !purego

#include "textflag.h"

// Interleave two contiguous real rows as one complex transform.
TEXT ·patchPack(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	ADD R2<<2, R1, R3
pack:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R3), [V1.S4]
	VST2.P [V0.S4, V1.S4], 32(R0)
	SUBS $4, R2
	BNE pack
	RET

TEXT ·patchStore(SB), NOSPLIT, $0-28
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	FMOVS scale+24(FP), F2
	VDUP V2.S[0], V2.S4
	ADD R2<<2, R0, R3
store:
	VLD2.P 32(R1), [V0.S4, V1.S4]
	VFMUL V2.S4, V0.S4, V0.S4
	VFMUL V2.S4, V1.S4, V1.S4
	VST1.P [V0.S4], 16(R0)
	VST1.P [V1.S4], 16(R3)
	SUBS $4, R2
	BNE store
	RET

// Visit bins 1 through width/2 and their mirrors. When width/2
// is not divisible by four, advance by two bins on the first step.
// Go handles DC and overwrites the shared Nyquist endpoint.
#define REVERSE(X) \
	VREV64 X.S4, X.S4; \
	VEXT $8, X.B16, X.B16, X.B16

#define START \
	ADD R2<<3, R0, R3; \
	SUB $32, R3; \
	ADD $8, R0; \
	ADD R2<<2, R1, R4; \
	ADD $16, R4; \
	ADD $8, R1; \
	MOVD $32, R5; \
	MOVD $16, R6; \
	TST $4, R2; \
	CSEL EQ, R5, R6, R6; \
	LSL $2, R2

#define STEP \
	ADD R6, R0; \
	ADD R6, R1; \
	SUB R6, R3; \
	ADD R6, R4; \
	SUBS R6, R2; \
	MOVD R5, R6

// Recover A and B from the positive and negative bins of FFT(a+i*b).
TEXT ·patchSplit(SB), NOSPLIT, $0-24
	MOVD src+8(FP), R0
	MOVD dst+0(FP), R1
	MOVD width+16(FP), R2
	FMOVS $0.5, F8
	VDUP V8.S[0], V8.S4
	START
split:
	VLD2 (R0), [V0.S4, V1.S4]
	VLD2 (R3), [V2.S4, V3.S4]
	REVERSE(V2)
	REVERSE(V3)
	VFADD V2.S4, V0.S4, V4.S4
	VFSUB V3.S4, V1.S4, V5.S4
	VFADD V3.S4, V1.S4, V6.S4
	VFSUB V0.S4, V2.S4, V7.S4
	VFMUL V8.S4, V4.S4, V4.S4
	VFMUL V8.S4, V5.S4, V5.S4
	VFMUL V8.S4, V6.S4, V6.S4
	VFMUL V8.S4, V7.S4, V7.S4
	VST2 [V4.S4, V5.S4], (R1)
	VST2 [V6.S4, V7.S4], (R4)
	STEP
	BNE split
	RET

// Combine two conjugated half spectra for the final forward transform.
TEXT ·patchJoin(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD width+16(FP), R2
	START
join:
	VLD2 (R1), [V0.S4, V1.S4]
	VLD2 (R4), [V2.S4, V3.S4]
	VFSUB V3.S4, V0.S4, V4.S4
	VFADD V2.S4, V1.S4, V5.S4
	VFADD V3.S4, V0.S4, V6.S4
	VFSUB V1.S4, V2.S4, V7.S4
	REVERSE(V6)
	REVERSE(V7)
	VST2 [V4.S4, V5.S4], (R0)
	VST2 [V6.S4, V7.S4], (R3)
	STEP
	BNE join
	RET
