#include "textflag.h"

// Preserve both Float64 divisions before narrowing. The caller corrects the
// target class and handles the scalar tail.
TEXT ·crossEntropyPlainGradientF32NEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD exp+8(FP), R1
	MOVD count+16(FP), R2
	FMOVD sum+24(FP), F16
	FMOVD divisor+32(FP), F17
	VDUP V16.D[0], V16.D2
	VDUP V17.D[0], V17.D2

grad8:
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
	WORD $0x6E70FC00 // FDIV V0.2D, V0.2D, V16.2D
	WORD $0x6E70FC21 // FDIV V1.2D, V1.2D, V16.2D
	WORD $0x6E70FC42 // FDIV V2.2D, V2.2D, V16.2D
	WORD $0x6E70FC63 // FDIV V3.2D, V3.2D, V16.2D
	WORD $0x6E71FC00 // FDIV V0.2D, V0.2D, V17.2D
	WORD $0x6E71FC21 // FDIV V1.2D, V1.2D, V17.2D
	WORD $0x6E71FC42 // FDIV V2.2D, V2.2D, V17.2D
	WORD $0x6E71FC63 // FDIV V3.2D, V3.2D, V17.2D
	VFCVTN V0.D2, V4.S2
	VFCVTN2 V1.D2, V4.S4
	VFCVTN V2.D2, V5.S2
	VFCVTN2 V3.D2, V5.S4
	VST1.P [V4.S4, V5.S4], 32(R0)
	SUBS $8, R2, R2
	BNE grad8
	RET
