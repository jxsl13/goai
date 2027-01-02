//go:build !purego

#include "textflag.h"

#define TWOPAIRS(LOADPAIR, LOOP) \
	LOADPAIR.P 32(R4), [V2.D2, V3.D2]; \
	VLD2.P 32(R2), [V4.D2, V5.D2]; \
	LOADPAIR.P 32(R1), [V0.D2, V1.D2]; \
	VFMUL V4.D2, V2.D2, V6.D2; \
	VFMUL V5.D2, V2.D2, V7.D2; \
	VFMLS V5.D2, V3.D2, V6.D2; \
	VFMLA V4.D2, V3.D2, V7.D2; \
	VFADD V6.D2, V0.D2, V8.D2; \
	VFADD V7.D2, V1.D2, V9.D2; \
	VFSUB V6.D2, V0.D2, V10.D2; \
	VFSUB V7.D2, V1.D2, V11.D2; \
	VST2.P [V8.D2, V9.D2], 32(R0); \
	VST2.P [V10.D2, V11.D2], 32(R5); \
	SUBS $2, R3; \
	BNE LOOP

// The radix-two pass is always last. Combine two adjacent positions.
TEXT ·twoPairs(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD width+24(FP), R3
	ADD R3<<4, R1, R4
	ADD R3<<4, R0, R5
	TBZ $0, R3, two
	// Skip the unit rotation on the unpaired first bin.
	VLD1.P 16(R1), [V0.D2]
	VLD1.P 16(R4), [V1.D2]
	VFADD V1.D2, V0.D2, V2.D2
	VFSUB V1.D2, V0.D2, V3.D2
	VST1.P [V2.D2], 16(R0)
	VST1.P [V3.D2], 16(R5)
	ADD $16, R2
	SUBS $1, R3
	BEQ done
two:
	TWOPAIRS(VLD2, two)
done:
	RET

// A packed input always has even width after the radix-four stages.
TEXT ·twoUnpack(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD width+24(FP), R3
	ADD R3<<4, R1, R4
	ADD R3<<4, R0, R5
unpack:
	TWOPAIRS(VLD1, unpack)
	RET

// Bin zero has unit roots. Keep each complex value in a single
// vector and swap the lanes for the quarter turn. V22 holds (-s, s).
#define THREEZERO \
	VLD1.P 16(R5), [V1.D2]; \
	VLD1.P 16(R6), [V2.D2]; \
	VLD1.P 16(R1), [V0.D2]; \
	VFADD V2.D2, V1.D2, V3.D2; \
	VFSUB V2.D2, V1.D2, V4.D2; \
	VFMUL V21.D2, V3.D2, V5.D2; \
	VEXT $8, V4.B16, V4.B16, V4.B16; \
	VFADD V3.D2, V0.D2, V7.D2; \
	VFMUL V22.D2, V4.D2, V6.D2; \
	VFSUB V5.D2, V0.D2, V5.D2; \
	VFSUB V6.D2, V5.D2, V8.D2; \
	VFADD V6.D2, V5.D2, V9.D2

// Read three streams, rotating the second and third before the
// sum and difference. The output rows of each group are contiguous.
TEXT ·threePairs(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD third+24(FP), R3
	MOVD width+32(FP), R4
	FMOVD sine+40(FP), F20
	FMOVD $0.5, F21
	VDUP V20.D[0], V20.D2
	VDUP V21.D[0], V21.D2
	ADD R3<<4, R1, R5
	ADD R3<<4, R5, R6
	TBZ $0, R4, group
	VFNEG V20.D2, V22.D2
	VMOV V20.D[1], V22.D[1]
	CMP $1, R4
	BNE group
first:
	THREEZERO
	VST1.P [V7.D2, V8.D2, V9.D2], 48(R0)
	SUBS $1, R3
	BNE first
	RET
group:
	MOVD R2, R7
	ADD R4<<4, R7, R8
	ADD R4<<4, R0, R9
	ADD R4<<4, R9, R10
	MOVD R4, R11
	TBZ $0, R4, three
	THREEZERO
	VST1.P [V7.D2], 16(R0)
	VST1.P [V8.D2], 16(R9)
	VST1.P [V9.D2], 16(R10)
	ADD $16, R7
	ADD $16, R8
	SUB $1, R11
three:
	VLD2.P 32(R5), [V2.D2, V3.D2]
	VLD2.P 32(R7), [V6.D2, V7.D2]
	VLD2.P 32(R6), [V4.D2, V5.D2]
	VLD2.P 32(R8), [V8.D2, V9.D2]
	VFMUL V6.D2, V2.D2, V10.D2
	VFMUL V6.D2, V3.D2, V11.D2
	VFMUL V8.D2, V4.D2, V12.D2
	VFMUL V8.D2, V5.D2, V13.D2
	VLD2.P 32(R1), [V0.D2, V1.D2]
	VFMLS V7.D2, V3.D2, V10.D2
	VFMLA V7.D2, V2.D2, V11.D2
	VFMLS V9.D2, V5.D2, V12.D2
	VFMLA V9.D2, V4.D2, V13.D2
	VFADD V12.D2, V10.D2, V2.D2
	VFADD V13.D2, V11.D2, V3.D2
	VFSUB V12.D2, V10.D2, V4.D2
	VFSUB V13.D2, V11.D2, V5.D2
	VFMUL V21.D2, V2.D2, V6.D2
	VFMUL V21.D2, V3.D2, V7.D2
	VFMUL V20.D2, V4.D2, V8.D2
	VFMUL V20.D2, V5.D2, V9.D2
	VFADD V2.D2, V0.D2, V10.D2
	VFADD V3.D2, V1.D2, V11.D2
	VFSUB V6.D2, V0.D2, V6.D2
	VFSUB V7.D2, V1.D2, V7.D2
	VST2.P [V10.D2, V11.D2], 32(R0)
	VFADD V9.D2, V6.D2, V12.D2
	VFSUB V8.D2, V7.D2, V13.D2
	VFSUB V9.D2, V6.D2, V14.D2
	VFADD V8.D2, V7.D2, V15.D2
	VST2.P [V12.D2, V13.D2], 32(R9)
	VST2.P [V14.D2, V15.D2], 32(R10)
	SUBS $2, R11
	BNE three
	MOVD R10, R0
	SUBS R4, R3
	BNE group
	RET

// Each pair combines bins k,k+1 with the conjugates at n-k,n-k-1.
// Keep dr*wi and dr*wr rounded before accumulating terms in di.
TEXT ·splitBins(SB), NOSPLIT, $0-56
	MOVD dst+0(FP), R0
	MOVD lo+8(FP), R1
	MOVD hi+16(FP), R2
	MOVD roots+24(FP), R3
	MOVD stride+32(FP), R4
	MOVD count+40(FP), R5
	FMOVD scale+48(FP), F16
	VDUP V16.D[0], V16.D2
	LSL $4, R4, R4
bins:
	VLD2 (R2), [V2.D2, V3.D2]
	VLD2.P 32(R1), [V0.D2, V1.D2]
	VLD2.P 32(R3), [V4.D2, V5.D2]
	VEXT $8, V2.B16, V2.B16, V2.B16
	VEXT $8, V3.B16, V3.B16, V3.B16
	VFSUB V2.D2, V0.D2, V6.D2
	VFADD V3.D2, V1.D2, V7.D2
	VFADD V2.D2, V0.D2, V8.D2
	VFSUB V3.D2, V1.D2, V9.D2
	VFMUL V5.D2, V6.D2, V10.D2
	VFMUL V4.D2, V6.D2, V11.D2
	VFMLA V4.D2, V7.D2, V10.D2
	VFMLS V5.D2, V7.D2, V11.D2
	VFADD V10.D2, V8.D2, V12.D2
	VFSUB V11.D2, V9.D2, V13.D2
	VFMUL V16.D2, V12.D2, V12.D2
	VFMUL V16.D2, V13.D2, V13.D2
	VZIP1 V13.D2, V12.D2, V14.D2
	VZIP2 V13.D2, V12.D2, V15.D2
	VST1.P [V14.D2], (R0)(R4)
	VST1.P [V15.D2], (R0)(R4)
	SUB $32, R2
	SUBS $1, R5
	BNE bins
	RET

// Conjugate four products in place for the second convolution pass.
TEXT ·conjugateProduct4(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD kernel+8(FP), R1
	MOVD groups+16(FP), R2
	MOVD R0, R3
	MOVD $0x8000000000000000, R4
	VMOV R4, V16.D[0]
	VDUP V16.D[0], V16.D2
loop:
	VLD2.P 32(R0), [V0.D2, V1.D2]
	VLD2.P 32(R1), [V2.D2, V3.D2]
	VLD2.P 32(R0), [V4.D2, V5.D2]
	VLD2.P 32(R1), [V6.D2, V7.D2]
	VFMUL V2.D2, V0.D2, V8.D2
	VFMUL V2.D2, V1.D2, V9.D2
	VFMUL V6.D2, V4.D2, V10.D2
	VFMUL V6.D2, V5.D2, V11.D2
	VFMLS V3.D2, V1.D2, V8.D2
	VFMLA V3.D2, V0.D2, V9.D2
	VFMLS V7.D2, V5.D2, V10.D2
	VFMLA V7.D2, V4.D2, V11.D2
	VEOR V16.B16, V9.B16, V9.B16
	VEOR V16.B16, V11.B16, V11.B16
	VST2.P [V8.D2, V9.D2], 32(R3)
	VST2.P [V10.D2, V11.D2], 32(R3)
	SUBS $1, R2
	BNE loop
	RET

// Fuse a four-column gather with the unit-root radix-three pass.
#define COLUMN3(A,B,C,OUT) \
	VFADD C, B, V13.D2; \
	VFSUB C, B, V14.D2; \
	VFMUL V21.D2, V13.D2, V15.D2; \
	VEXT $8, V14.B16, V14.B16, V14.B16; \
	VFADD V13.D2, A, V16.D2; \
	VFMUL V22.D2, V14.D2, V14.D2; \
	VFSUB V15.D2, A, V15.D2; \
	VFSUB V14.D2, V15.D2, V17.D2; \
	VFADD V14.D2, V15.D2, V18.D2; \
	VST1.P [V16.D2, V17.D2, V18.D2], 48(OUT)

TEXT ·threeColumns(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD packed+16(FP), R4
	MOVD stride+24(FP), R2
	MOVD third+32(FP), R3
	FMOVD sine+40(FP), F20
	FMOVD $0.5, F21
	VDUP V21.D[0], V21.D2
	VDUP V20.D[0], V20.D2
	VFNEG V20.D2, V22.D2
	VMOV V20.D[1], V22.D[1]
	// Packed inverse input requires conjugation before the first pass.
	VEOR V12.B16, V12.B16, V12.B16
	CBZ R4, columns
	MOVD R4, R1
	MOVD $0x8000000000000000, R7
	VMOV R7, V12.D[1]
columns:
	MOVD (R0), R8
	MOVD 24(R0), R9
	MOVD 48(R0), R10
	MOVD 72(R0), R11
	LSL $4, R2
	MUL R2, R3, R4
	ADD R4, R1, R5
	ADD R4, R5, R6
gather:
	VLD1.P (R1)(R2), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P (R5)(R2), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1.P (R6)(R2), [V8.D2, V9.D2, V10.D2, V11.D2]
	VEOR V12.B16, V0.B16, V0.B16
	VEOR V12.B16, V1.B16, V1.B16
	VEOR V12.B16, V2.B16, V2.B16
	VEOR V12.B16, V3.B16, V3.B16
	VEOR V12.B16, V4.B16, V4.B16
	VEOR V12.B16, V5.B16, V5.B16
	VEOR V12.B16, V6.B16, V6.B16
	VEOR V12.B16, V7.B16, V7.B16
	VEOR V12.B16, V8.B16, V8.B16
	VEOR V12.B16, V9.B16, V9.B16
	VEOR V12.B16, V10.B16, V10.B16
	VEOR V12.B16, V11.B16, V11.B16
	COLUMN3(V0.D2, V4.D2, V8.D2, R8)
	COLUMN3(V1.D2, V5.D2, V9.D2, R9)
	COLUMN3(V2.D2, V6.D2, V10.D2, R10)
	COLUMN3(V3.D2, V7.D2, V11.D2, R11)
	SUBS $1, R3
	BNE gather
	RET

// Write four complex values per row to inverse scratch or forward output.
TEXT ·scatterColumns(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD out+8(FP), R4
	MOVD src+16(FP), R1
	MOVD stride+24(FP), R2
	MOVD height+32(FP), R3
	FMOVD scale+40(FP), F4
	VDUP V4.D[0], V4.D2
	LSL $4, R2
	MOVD (R1), R5
	MOVD 24(R1), R6
	MOVD 48(R1), R7
	MOVD 72(R1), R8
	CBZ R4, direct
	MOVD R4, R0
scaled:
	VLD1.P 16(R5), [V0.D2]
	VLD1.P 16(R6), [V1.D2]
	VLD1.P 16(R7), [V2.D2]
	VLD1.P 16(R8), [V3.D2]
	VFMUL V4.D2, V0.D2, V0.D2
	VFMUL V4.D2, V1.D2, V1.D2
	VFMUL V4.D2, V2.D2, V2.D2
	VFMUL V4.D2, V3.D2, V3.D2
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], (R0)(R2)
	SUBS $1, R3
	BNE scaled
	RET
direct:
	VLD1.P 16(R5), [V0.D2]
	VLD1.P 16(R6), [V1.D2]
	VLD1.P 16(R7), [V2.D2]
	VLD1.P 16(R8), [V3.D2]
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], (R0)(R2)
	SUBS $1, R3
	BNE direct
	RET

// Contiguous half rows, n divisible by four. Visit each mirror pair
// from both ends. Keep both sets of roots to preserve their separate
// rounding. The last two stores agree on the middle frequency.
TEXT ·splitContiguous(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD n+24(FP), R3
	FMOVD scale+32(FP), F24
	VDUP V24.D[0], V24.D2
	ADD R3<<4, R0, R4
	ADD R3<<4, R1, R5
	ADD R3<<4, R2, R6
	SUB $32, R4
	SUB $32, R5
	SUB $32, R6
	ADD $16, R0
	ADD $16, R1
	ADD $16, R2
both:
	VLD2 (R5), [V2.D2, V3.D2]
	VLD2 (R6), [V6.D2, V7.D2]
	VLD2.P 32(R1), [V0.D2, V1.D2]
	VLD2.P 32(R2), [V4.D2, V5.D2]
	VEXT $8, V2.B16, V2.B16, V2.B16
	VEXT $8, V3.B16, V3.B16, V3.B16
	VEXT $8, V6.B16, V6.B16, V6.B16
	VEXT $8, V7.B16, V7.B16, V7.B16
	VFSUB V2.D2, V0.D2, V8.D2
	VFSUB V0.D2, V2.D2, V9.D2
	VFADD V3.D2, V1.D2, V10.D2
	VFADD V2.D2, V0.D2, V11.D2
	VFMUL V5.D2, V8.D2, V14.D2
	VFMUL V4.D2, V8.D2, V15.D2
	VFMUL V7.D2, V9.D2, V16.D2
	VFMUL V6.D2, V9.D2, V17.D2
	VFSUB V3.D2, V1.D2, V12.D2
	VFSUB V1.D2, V3.D2, V13.D2
	VFMLA V4.D2, V10.D2, V14.D2
	VFMLS V5.D2, V10.D2, V15.D2
	VFMLA V6.D2, V10.D2, V16.D2
	VFMLS V7.D2, V10.D2, V17.D2
	VFADD V14.D2, V11.D2, V18.D2
	VFSUB V15.D2, V12.D2, V19.D2
	VFADD V16.D2, V11.D2, V20.D2
	VFSUB V17.D2, V13.D2, V21.D2
	VFMUL V24.D2, V18.D2, V18.D2
	VFMUL V24.D2, V19.D2, V19.D2
	VFMUL V24.D2, V20.D2, V20.D2
	VFMUL V24.D2, V21.D2, V21.D2
	VST2.P [V18.D2, V19.D2], 32(R0)
	VEXT $8, V20.B16, V20.B16, V20.B16
	VEXT $8, V21.B16, V21.B16, V21.B16
	VST2 [V20.D2, V21.D2], (R4)
	SUB $32, R4
	SUB $32, R5
	SUB $32, R6
	SUBS $4, R3
	BNE both
	RET
