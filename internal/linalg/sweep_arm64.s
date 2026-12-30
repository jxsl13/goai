//go:build !purego && !race

#include "textflag.h"

// Rotate eight independent rows. Keep the lower output in registers
// for the next pair. high points at the rightmost column of this sweep.
TEXT ·rotateStrip(SB), NOSPLIT, $0-32
	MOVD high+0(FP), R0
	MOVD stride+8(FP), R1
	MOVD pairs+16(FP), R2
	MOVD count+24(FP), R3
	LSL $3, R1
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
pair:
	SUB R1, R0, R4
	VLD1R.P 8(R2), [V16.D2]
	VLD1R.P 8(R2), [V17.D2]
	VLD1 (R4), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFMUL V16.D2, V0.D2, V8.D2
	VFMUL V16.D2, V1.D2, V9.D2
	VFMUL V16.D2, V2.D2, V10.D2
	VFMUL V16.D2, V3.D2, V11.D2
	VFMUL V16.D2, V4.D2, V12.D2
	VFMUL V16.D2, V5.D2, V13.D2
	VFMUL V16.D2, V6.D2, V14.D2
	VFMUL V16.D2, V7.D2, V15.D2
	VFMLA V17.D2, V4.D2, V8.D2
	VFMLA V17.D2, V5.D2, V9.D2
	VFMLA V17.D2, V6.D2, V10.D2
	VFMLA V17.D2, V7.D2, V11.D2
	VFMLS V17.D2, V0.D2, V12.D2
	VFMLS V17.D2, V1.D2, V13.D2
	VFMLS V17.D2, V2.D2, V14.D2
	VFMLS V17.D2, V3.D2, V15.D2
	VST1 [V8.D2, V9.D2, V10.D2, V11.D2], (R0)
	VMOV V12.B16, V0.B16
	VMOV V13.B16, V1.B16
	VMOV V14.B16, V2.B16
	VMOV V15.B16, V3.B16
	MOVD R4, R0
	SUBS $1, R3
	BNE pair
	VST1 [V0.D2, V1.D2, V2.D2, V3.D2], (R0)
	RET

// Subtract a*e + b*u, rounding a*e before the fused multiply-add.
// n is a positive multiple of eight.
TEXT ·rankTwo8(SB), NOSPLIT, $0-48
	MOVD row+0(FP), R0
	MOVD u+8(FP), R1
	MOVD e+16(FP), R2
	MOVD n+24(FP), R3
	MOVD a+32(FP), R4
	MOVD b+40(FP), R5
	VDUP R4, V16.D2
	VDUP R5, V17.D2
rankLoop:
	VLD1.P 64(R2), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VLD1 (R0), [V8.D2, V9.D2, V10.D2, V11.D2]
	VFMUL V16.D2, V0.D2, V0.D2
	VFMUL V16.D2, V1.D2, V1.D2
	VFMUL V16.D2, V2.D2, V2.D2
	VFMUL V16.D2, V3.D2, V3.D2
	VFMLA V17.D2, V4.D2, V0.D2
	VFMLA V17.D2, V5.D2, V1.D2
	VFMLA V17.D2, V6.D2, V2.D2
	VFMLA V17.D2, V7.D2, V3.D2
	VFSUB V0.D2, V8.D2, V8.D2
	VFSUB V1.D2, V9.D2, V9.D2
	VFSUB V2.D2, V10.D2, V10.D2
	VFSUB V3.D2, V11.D2, V11.D2
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
	SUBS $8, R3
	BNE rankLoop
	RET
