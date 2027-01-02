//go:build !purego

#include "textflag.h"

// All groups of an image radix-five pass. Each source row starts
// stride complex values after the last. Output rows are width apart.
TEXT ·fivePairs(SB), NOSPLIT, $0-48
#define LOADPAIR VLD2
#define STOREPAIR VST2
#define IMAGEPASS
#include "five_pairs.h"
#undef IMAGEPASS
#undef STOREPAIR
#undef LOADPAIR

// The eight-point rows already separate real and imaginary lanes.
// Keep that layout until the last radix-five pass restores complex order.
TEXT ·speechShort(SB), NOSPLIT, $0-48
#define LOADPAIR VLD1
#define STOREPAIR VST1
#define SHORTPASS
#include "five_pairs.h"
#undef SHORTPASS
#undef STOREPAIR
#undef LOADPAIR

TEXT ·speechLong(SB), NOSPLIT, $0-48
#define LOADPAIR VLD1
#define STOREPAIR VST2
#include "five_pairs.h"
#undef STOREPAIR
#undef LOADPAIR

// Walk inwards from bins 1 and 199, two at a time. The two middle
// results coincide at bin 100, where both dr and si are zero.
TEXT ·powerPairs(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD scratch+8(FP), R1
	MOVD rotations+16(FP), R2
	ADD $1584, R0, R3
	ADD $3168, R1, R4
	ADD $8, R0
	ADD $16, R1
	MOVD $50, R5
	FMOVD $0.5, F20
	VDUP V20.D[0], V20.D2
power:
	VLD2 (R4), [V2.D2, V3.D2]
	VLD2.P 32(R1), [V0.D2, V1.D2]
	VLD1.P 64(R2), [V4.D2, V5.D2, V6.D2, V7.D2]
	VEXT $8, V2.B16, V2.B16, V2.B16
	VEXT $8, V3.B16, V3.B16, V3.B16
	VFSUB V2.D2, V0.D2, V8.D2
	VFADD V3.D2, V1.D2, V9.D2
	VFADD V2.D2, V0.D2, V10.D2
	VFSUB V3.D2, V1.D2, V11.D2
	// Compute the terms in dr first to match speechPower's rounding.
	VFNEG V8.D2, V16.D2
	VFMUL V5.D2, V8.D2, V12.D2
	VFMUL V4.D2, V16.D2, V13.D2
	VFMUL V7.D2, V16.D2, V14.D2
	VFMUL V6.D2, V8.D2, V15.D2
	VFMLA V4.D2, V9.D2, V12.D2
	VFMLA V5.D2, V9.D2, V13.D2
	VFMLA V6.D2, V9.D2, V14.D2
	VFMLA V7.D2, V9.D2, V15.D2
	VFADD V10.D2, V12.D2, V12.D2
	VFADD V11.D2, V13.D2, V13.D2
	VFADD V10.D2, V14.D2, V14.D2
	VFSUB V11.D2, V15.D2, V15.D2
	VFMUL V20.D2, V12.D2, V12.D2
	VFMUL V20.D2, V14.D2, V14.D2
	VFMUL V20.D2, V13.D2, V13.D2
	VFMUL V20.D2, V15.D2, V15.D2
	VFMUL V12.D2, V12.D2, V12.D2
	VFMUL V14.D2, V14.D2, V14.D2
	VFMLA V13.D2, V13.D2, V12.D2
	VFMLA V15.D2, V15.D2, V14.D2
	VST1.P [V12.D2], 16(R0)
	VEXT $8, V14.B16, V14.B16, V14.B16
	VST1 [V14.D2], (R3)
	SUB $32, R4
	SUB $16, R3
	SUBS $1, R5
	BNE power
	RET

// Twenty-five eight-point DFTs, each vector holding one complex value.
// Each source pointer follows one column in bit-reversed order.
TEXT ·eightRows(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD samples+8(FP), R1
	MOVD rotations+16(FP), R2
	VLD1.P 64(R2), [V16.D2, V17.D2, V18.D2, V19.D2]
	VLD1 (R2), [V20.D2, V21.D2]
	ADD $1600, R1, R2
	ADD $800, R1, R3
	ADD $2400, R1, R4
	ADD $400, R1, R5
	ADD $2000, R1, R6
	ADD $1200, R1, R7
	ADD $2800, R1, R8
	MOVD $25, R9
row:
	VLD1.P 16(R3), [V2.D2]
	VLD1.P 16(R4), [V3.D2]
	VLD1.P 16(R7), [V6.D2]
	VLD1.P 16(R8), [V7.D2]
	VLD1.P 16(R1), [V0.D2]
	VLD1.P 16(R2), [V1.D2]
	VLD1.P 16(R5), [V4.D2]
	VLD1.P 16(R6), [V5.D2]
	VFSUB V3.D2, V2.D2, V11.D2
	VFSUB V7.D2, V6.D2, V15.D2
	VFADD V3.D2, V2.D2, V10.D2
	VFADD V7.D2, V6.D2, V14.D2
	VEXT $8, V11.B16, V11.B16, V22.B16
	VEXT $8, V15.B16, V15.B16, V23.B16
	VFMUL V18.D2, V11.D2, V11.D2
	VFMUL V18.D2, V15.D2, V15.D2
	VFADD V5.D2, V4.D2, V12.D2
	VFSUB V5.D2, V4.D2, V13.D2
	VFADD V1.D2, V0.D2, V8.D2
	VFSUB V1.D2, V0.D2, V9.D2
	VFMLA V19.D2, V22.D2, V11.D2
	VFMLA V19.D2, V23.D2, V15.D2
	VFADD V14.D2, V12.D2, V4.D2
	VFSUB V14.D2, V12.D2, V6.D2
	VFADD V10.D2, V8.D2, V0.D2
	VFSUB V10.D2, V8.D2, V2.D2
	VFADD V15.D2, V13.D2, V5.D2
	VFSUB V15.D2, V13.D2, V7.D2
	VEXT $8, V6.B16, V6.B16, V24.B16
	VFMUL V18.D2, V6.D2, V6.D2
	VEXT $8, V5.B16, V5.B16, V23.B16
	VEXT $8, V7.B16, V7.B16, V25.B16
	VFMUL V16.D2, V5.D2, V5.D2
	VFMUL V20.D2, V7.D2, V7.D2
	VFADD V11.D2, V9.D2, V1.D2
	VFSUB V11.D2, V9.D2, V3.D2
	VFMLA V19.D2, V24.D2, V6.D2
	VFMLA V17.D2, V23.D2, V5.D2
	VFMLA V21.D2, V25.D2, V7.D2
	VFADD V4.D2, V0.D2, V8.D2
	VFSUB V4.D2, V0.D2, V12.D2
	VFADD V6.D2, V2.D2, V10.D2
	VFSUB V6.D2, V2.D2, V14.D2
	VFADD V5.D2, V1.D2, V9.D2
	VFSUB V5.D2, V1.D2, V13.D2
	VFADD V7.D2, V3.D2, V11.D2
	VFSUB V7.D2, V3.D2, V15.D2
	// Transpose each pair of complex outputs into real and imaginary lanes.
	VST2.P [V8.D2, V9.D2], 32(R0)
	VST2.P [V10.D2, V11.D2], 32(R0)
	VST2.P [V12.D2, V13.D2], 32(R0)
	VST2.P [V14.D2, V15.D2], 32(R0)
	SUBS $1, R9
	BNE row
	RET
