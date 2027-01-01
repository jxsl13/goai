#include "textflag.h"

// Check the entire product before modifying X. A NaN requires replay
// with the ordinary matmul backend and its payload propagation order.
#define SELF(D, S) WORD $(0x4e60e400 | (S)<<16 | (S)<<5 | (D))

TEXT ·muonFinish16(SB), NOSPLIT, $0-33
	MOVD product+8(FP), R1
	MOVD count+24(FP), R2
	VMOVI $255, V12.B16
	VMOVI $255, V13.B16
check:
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
	SELF(4, 0)
	SELF(5, 1)
	SELF(6, 2)
	SELF(7, 3)
	VAND V4.B16, V6.B16, V4.B16
	VAND V5.B16, V7.B16, V5.B16
	VAND V4.B16, V12.B16, V12.B16
	VAND V5.B16, V13.B16, V13.B16
	SUBS $8, R2
	BNE check
	VAND V13.B16, V12.B16, V12.B16
	WORD $0x6e31a98c // UMINV B12, V12.16B
	VMOV V12.B[0], R3
	CBZ R3, replay

	MOVD x+0(FP), R0
	MOVD product+8(FP), R1
	MOVD count+24(FP), R2
	FMOVD alpha+16(FP), F16
	VDUP V16.D[0], V16.D2
update:
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VFMLA V0.D2, V16.D2, V4.D2
	VFMLA V1.D2, V16.D2, V5.D2
	VFMLA V2.D2, V16.D2, V6.D2
	VFMLA V3.D2, V16.D2, V7.D2
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R0)
	SUBS $8, R2
	BNE update
	MOVD $1, R3
replay:
	MOVB R3, ret+32(FP)
	RET
