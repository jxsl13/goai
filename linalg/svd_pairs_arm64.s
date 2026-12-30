//go:build !purego && !race

#include "textflag.h"

// Match the scalar ARM64 contraction order in both Jacobi updates.
// Each lane computes FMA(-s,b,c*a) and FMA(c,b,s*a) from the old pair.
TEXT ·rotateJacobi8(SB), NOSPLIT, $0-40
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD n+16(FP), R2
	MOVD c+24(FP), R3
	MOVD s+32(FP), R4
	VDUP R3, V16.D2
	VDUP R4, V17.D2
rotate:
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFMUL V16.D2, V0.D2, V8.D2
	VFMUL V16.D2, V1.D2, V9.D2
	VFMUL V16.D2, V2.D2, V10.D2
	VFMUL V16.D2, V3.D2, V11.D2
	VFMUL V17.D2, V0.D2, V12.D2
	VFMUL V17.D2, V1.D2, V13.D2
	VFMUL V17.D2, V2.D2, V14.D2
	VFMUL V17.D2, V3.D2, V15.D2
	VFMLS V17.D2, V4.D2, V8.D2
	VFMLS V17.D2, V5.D2, V9.D2
	VFMLS V17.D2, V6.D2, V10.D2
	VFMLS V17.D2, V7.D2, V11.D2
	VFMLA V16.D2, V4.D2, V12.D2
	VFMLA V16.D2, V5.D2, V13.D2
	VFMLA V16.D2, V6.D2, V14.D2
	VFMLA V16.D2, V7.D2, V15.D2
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
	VST1.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R1)
	SUBS $8, R2
	BNE rotate
	RET
