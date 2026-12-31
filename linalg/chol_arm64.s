//go:build !purego && !race

#include "textflag.h"

// Four rows share one pivot. Two vector registers per row preserve
// dot4's independent accumulators. n is a positive multiple of four.
TEXT ·cholDots(SB), NOSPLIT, $0-80
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD c+16(FP), R2
	MOVD d+24(FP), R3
	MOVD p+32(FP), R4
	MOVD n+40(FP), R5
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
dots:
	VLD1.P 32(R4), [V16.D2, V17.D2]
	VLD1.P 32(R0), [V8.D2, V9.D2]
	VLD1.P 32(R1), [V10.D2, V11.D2]
	VLD1.P 32(R2), [V12.D2, V13.D2]
	VLD1.P 32(R3), [V14.D2, V15.D2]
	VFMLA V16.D2, V8.D2, V0.D2
	VFMLA V17.D2, V9.D2, V1.D2
	VFMLA V16.D2, V10.D2, V2.D2
	VFMLA V17.D2, V11.D2, V3.D2
	VFMLA V16.D2, V12.D2, V4.D2
	VFMLA V17.D2, V13.D2, V5.D2
	VFMLA V16.D2, V14.D2, V6.D2
	VFMLA V17.D2, V15.D2, V7.D2
	SUBS $4, R5
	BNE dots
	VFADDP V1.D2, V0.D2, V0.D2
	VFADDP V3.D2, V2.D2, V2.D2
	VFADDP V5.D2, V4.D2, V4.D2
	VFADDP V7.D2, V6.D2, V6.D2
	VFADDP V2.D2, V0.D2, V0.D2
	VFADDP V6.D2, V4.D2, V4.D2
	VMOV V0.D[1], V1.D[0]
	VMOV V4.D[1], V5.D[0]
	FMOVD F0, sa+48(FP)
	FMOVD F1, sb+56(FP)
	FMOVD F4, sc+64(FP)
	FMOVD F5, sd+72(FP)
	RET

// Update eight independent right-hand sides in ascending k order.
TEXT ·cholSub8(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD step+32(FP), R4
	MOVD count+40(FP), R5
	LSL $3, R3
	LSL $3, R4
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
substitute:
	VLD1.P (R1)(R3), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1R (R2), [V8.D2]
	ADD R4, R2
	VFMLS V8.D2, V4.D2, V0.D2
	VFMLS V8.D2, V5.D2, V1.D2
	VFMLS V8.D2, V6.D2, V2.D2
	VFMLS V8.D2, V7.D2, V3.D2
	SUBS $1, R5
	BNE substitute
	VST1 [V0.D2, V1.D2, V2.D2, V3.D2], (R0)
	RET

// Share each weight across two groups of eight right-hand sides.
TEXT ·cholSub16(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD stride+24(FP), R3
	MOVD step+32(FP), R4
	MOVD count+40(FP), R5
	LSL $3, R3
	SUB $64, R3
	LSL $3, R4
	ADD $64, R0, R6
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R6), [V4.D2, V5.D2, V6.D2, V7.D2]
sub16:
	VLD1.P 64(R1), [V8.D2, V9.D2, V10.D2, V11.D2]
	VLD1.P (R1)(R3), [V12.D2, V13.D2, V14.D2, V15.D2]
	VLD1R (R2), [V16.D2]
	ADD R4, R2
	VFMLS V16.D2, V8.D2, V0.D2
	VFMLS V16.D2, V9.D2, V1.D2
	VFMLS V16.D2, V10.D2, V2.D2
	VFMLS V16.D2, V11.D2, V3.D2
	VFMLS V16.D2, V12.D2, V4.D2
	VFMLS V16.D2, V13.D2, V5.D2
	VFMLS V16.D2, V14.D2, V6.D2
	VFMLS V16.D2, V15.D2, V7.D2
	SUBS $1, R5
	BNE sub16
	VST1 [V0.D2, V1.D2, V2.D2, V3.D2], (R0)
	VST1 [V4.D2, V5.D2, V6.D2, V7.D2], (R6)
	RET
