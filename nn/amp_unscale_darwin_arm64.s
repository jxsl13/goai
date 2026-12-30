#include "textflag.h"

// Track the largest sign-stripped source bit pattern. FP32 output
// overflow during narrowing alone must not trigger the scaler.
#define LOAD_HALF \
 VLD1.P 32(R1), [V0.H8,V1.H8]; \
 VSHL $1, V0.H8, V2.H8; \
 VSHL $1, V1.H8, V3.H8; \
 VUMAX V2.H8, V16.H8, V16.H8; \
 VUMAX V3.H8, V17.H8, V17.H8

#define SCALE_HALF \
 WORD $0x6e32dc84; /* FMUL V4.4S, V4.4S, V18.4S */ \
 WORD $0x6e32dca5; /* FMUL V5.4S, V5.4S, V18.4S */ \
 WORD $0x6e32dcc6; /* FMUL V6.4S, V6.4S, V18.4S */ \
 WORD $0x6e32dce7; /* FMUL V7.4S, V7.4S, V18.4S */ \
 VST1.P [V4.S4,V5.S4,V6.S4,V7.S4], 64(R0); \
 SUBS $16, R2, R2

TEXT ·unscaleHalfNEON(SB), NOSPLIT, $0-33
 MRS FPCR, R4
 CBNZ R4, replay
 MOVD out+0(FP), R0
 MOVD grad+8(FP), R1
 MOVD count+16(FP), R2
 FMOVS inv+24(FP), F18
 VDUP V18.S[0], V18.S4
 VEOR V16.B16, V16.B16, V16.B16
 VEOR V17.B16, V17.B16, V17.B16
 MOVBU bf16+28(FP), R3
 CBNZ R3, bf
 MOVD $0xf800, R4
fp16loop:
 LOAD_HALF
 WORD $0x0e217804 // FCVTL V4.4S, V0.4H
 WORD $0x4e217805 // FCVTL2 V5.4S, V0.8H
 WORD $0x0e217826 // FCVTL V6.4S, V1.4H
 WORD $0x4e217827 // FCVTL2 V7.4S, V1.8H
 SCALE_HALF
 BNE fp16loop
 B check
bf:
 MOVD $0xff00, R4
bf16loop:
 LOAD_HALF
 WORD $0x2e613804 // SHLL V4.4S, V0.4H, #16
 WORD $0x6e613805 // SHLL2 V5.4S, V0.8H, #16
 WORD $0x2e613826 // SHLL V6.4S, V1.4H, #16
 WORD $0x6e613827 // SHLL2 V7.4S, V1.8H, #16
 SCALE_HALF
 BNE bf16loop
check:
 VUMAX V16.H8, V17.H8, V16.H8
 VUMAXV V16.H8, V16
 VMOV V16.H[0], R3
 CMP R4, R3
 CSET LO, R3
 MOVB R3, ok+32(FP)
 RET
replay:
 MOVB ZR, ok+32(FP)
 RET
