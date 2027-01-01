#include "textflag.h"

#define GRAD16 \
	VLD1.P 16(R1), [V19.H8]; \
	WORD $0x2e613a74; /* SHLL V20.4S, V19.4H, #16 */ \
	WORD $0x6e613a75  /* SHLL2 V21.4S, V19.8H, #16 */
#define GRAD32 VLD1.P 32(R1), [V20.S4,V21.S4]

// Match the tiled path's FP64 contractions, then round through FP32.
// A NaN in the velocity propagates to the weight. Check all eight
// narrowed words before writing either destination and replay on NaN.
#define SGD_BF16(LOAD) \
	MOVD ZR,R4; MRS FPCR,R5; CBNZ R5,done; \
	MOVD p+0(FP),R0; MOVD grad+8(FP),R1; MOVD velocity+16(FP),R2; MOVD n+24(FP),R3; \
	FMOVD lr+32(FP),F16; VDUP V16.D[0],V16.D2; \
	FMOVD momentum+40(FP),F17; VDUP V17.D[0],V17.D2; MOVD $0xff00,R6; \
	loop: VLD1 (R0),[V18.H8]; LOAD; \
	WORD $0x2e613a56; /* SHLL V22.4S, V18.4H, #16 */ \
	WORD $0x6e613a57; /* SHLL2 V23.4S, V18.8H, #16 */ \
	VFCVTL V20.S2,V4.D2; VFCVTL2 V20.S4,V5.D2; \
	VFCVTL V21.S2,V6.D2; VFCVTL2 V21.S4,V7.D2; \
	VFCVTL V22.S2,V0.D2; VFCVTL2 V22.S4,V1.D2; \
	VFCVTL V23.S2,V2.D2; VFCVTL2 V23.S4,V3.D2; \
	CBZ R2,apply; VLD1 (R2),[V8.D2,V9.D2,V10.D2,V11.D2]; \
	VFMLA V8.D2,V17.D2,V4.D2; VFMLA V9.D2,V17.D2,V5.D2; \
	VFMLA V10.D2,V17.D2,V6.D2; VFMLA V11.D2,V17.D2,V7.D2; \
	apply: VFMLS V4.D2,V16.D2,V0.D2; VFMLS V5.D2,V16.D2,V1.D2; \
	VFMLS V6.D2,V16.D2,V2.D2; VFMLS V7.D2,V16.D2,V3.D2; \
	VFCVTN V0.D2,V8.S2; VFCVTN2 V1.D2,V8.S4; \
	VFCVTN V2.D2,V9.S2; VFCVTN2 V3.D2,V9.S4; \
	WORD $0x0ea1690a; /* BFCVTN V10.4H, V8.4S */ \
	WORD $0x4ea1692a; /* BFCVTN2 V10.8H, V9.4S */ \
	VSHL $1,V10.H8,V11.H8; VUMAXV V11.H8,V11; VMOV V11.H[0],R5; CMP R6,R5; BHI done; \
	CBZ R2,store; VST1.P [V4.D2,V5.D2,V6.D2,V7.D2],64(R2); \
	store: VST1.P [V10.H8],16(R0); ADD $8,R4; CMP R3,R4; BLT loop; \
	done: MOVD R4,done+48(FP); RET

TEXT ·sgdBF16Weights16(SB), NOSPLIT, $0-56
	SGD_BF16(GRAD16)

TEXT ·sgdBF16Weights32(SB), NOSPLIT, $0-56
	SGD_BF16(GRAD32)
