#include "textflag.h"

#define CLIP_FMUL(dst, lhs, rhs) WORD $(0x6e60dc00 | (rhs)<<16 | (lhs)<<5 | (dst))

#define UNSCALE_LOAD32 	VLD1.P 16(R1), [V0.S4]; VFCVTL V0.S2, V1.D2; VFCVTL2 V0.S4, V2.D2
#define UNSCALE_LOAD64 VLD1.P 32(R1), [V1.D2, V2.D2]

// Detect non-finite results at Float64 precision before narrowing, as the
// existing scalar route does.
#define UNSCALE(LOAD) 	MOVD out+0(FP), R0; MOVD grad+8(FP), R1; MOVD count+16(FP), R2; 	FMOVD inv+24(FP), F16; VDUP V16.D[0], V16.D2; 	MOVD $0x7fefffffffffffff, R3; VDUP R3, V17.D2; VMOVI $255, V18.B16; 	unscale4: 	LOAD; 	CLIP_FMUL(1, 1, 16); CLIP_FMUL(2, 2, 16); 	WORD $0x4ee0f823; /* FABS V3.2D, V1.2D */ 	WORD $0x4ee0f844; /* FABS V4.2D, V2.2D */ 	WORD $0x6e63e623; /* FCMGE V3.2D, V17.2D, V3.2D */ 	WORD $0x6e64e624; /* FCMGE V4.2D, V17.2D, V4.2D */ 	VAND V4.B16, V3.B16, V3.B16; VAND V3.B16, V18.B16, V18.B16; 	VFCVTN V1.D2, V0.S2; VFCVTN2 V2.D2, V0.S4; 	VST1.P [V0.S4], 16(R0); 	SUBS $4, R2, R2; BNE unscale4; 	WORD $0x6e31aa52; /* UMINV B18, V18.16B */ 	VMOV V18.B[0], R4; CMP $255, R4; CSET NE, R4; 	MOVB R4, bad+32(FP); RET

// Float32 squares are exactly representable in Float64. Multiply both
// pairs in vectors, then add all four elements in input order.
TEXT ·sumSqF32OrderedNEON(SB), NOSPLIT, $0-32
	MOVD grad+0(FP), R0
	MOVD count+8(FP), R1
	FMOVD initial+16(FP), F8
sumsq32:
	VLD1.P 16(R0), [V0.S4]
	VFCVTL V0.S2, V1.D2
	VFCVTL2 V0.S4, V2.D2
	CLIP_FMUL(1, 1, 1)
	CLIP_FMUL(2, 2, 2)
	VDUP V1.D[1], V3.D2
	VDUP V2.D[1], V4.D2
	FADDD F1, F8, F8
	FADDD F3, F8, F8
	FADDD F2, F8, F8
	FADDD F4, F8, F8
	SUBS $4, R1, R1
	BNE sumsq32
	FMOVD F8, sum+24(FP)
	RET

TEXT ·scaleGradF32NEON(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD grad+8(FP), R1
	MOVD count+16(FP), R2
	FMOVD scale+24(FP), F16
	VDUP V16.D[0], V16.D2
scale32:
	VLD1.P 16(R1), [V0.S4]
	VFCVTL V0.S2, V1.D2
	VFCVTL2 V0.S4, V2.D2
	CLIP_FMUL(1, 1, 16)
	CLIP_FMUL(2, 2, 16)
	VFCVTN V1.D2, V0.S2
	VFCVTN2 V2.D2, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUBS $4, R2, R2
	BNE scale32
	RET

TEXT ·scaleGradF64NEON(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD grad+8(FP), R1
	MOVD count+16(FP), R2
	FMOVD scale+24(FP), F16
	VDUP V16.D[0], V16.D2
scale64:
	VLD1.P 32(R1), [V0.D2, V1.D2]
	CLIP_FMUL(0, 0, 16)
	CLIP_FMUL(1, 1, 16)
	VST1.P [V0.D2, V1.D2], 32(R0)
	SUBS $4, R2, R2
	BNE scale64
	RET

TEXT ·unscaleGradF32NEON(SB), NOSPLIT, $0-33
	UNSCALE(UNSCALE_LOAD32)

TEXT ·unscaleGradF64NEON(SB), NOSPLIT, $0-33
	UNSCALE(UNSCALE_LOAD64)
