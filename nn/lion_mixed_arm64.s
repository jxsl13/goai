#include "textflag.h"

// Two independent FP64 lanes. A pair that produces NaN is left to
// the scalar tail to preserve the original payload selection.
#define LION_ARGS \
 MOVD p+0(FP), R0; MOVD grad+8(FP), R1; \
 MOVD m+16(FP), R2; MOVD n+24(FP), R3; MOVD ZR, R4; \
 FMOVD b1+32(FP), F16; VDUP V16.D[0], V16.D2; \
 FMOVD b2+40(FP), F17; VDUP V17.D[0], V17.D2; \
 FMOVD c1+48(FP), F18; VDUP V18.D[0], V18.D2; \
 FMOVD c2+56(FP), F19; VDUP V19.D[0], V19.D2; \
 FMOVD lr+64(FP), F20; VDUP V20.D[0], V20.D2; \
 FMOVD wd+72(FP), F21; VDUP V21.D[0], V21.D2; \
 FMOVD $1.0, F22; VDUP V22.D[0], V22.D2; \
 FMOVD $-1.0, F23; VDUP V23.D[0], V23.D2; \
 VEOR V24.B16, V24.B16, V24.B16

#define LOAD32 VLD1 (R0), [V0.S2]; VLD1.P 8(R1), [V1.S2]; VFCVTL V0.S2, V0.D2; VFCVTL V1.S2, V1.D2
#define LOAD64 VLD1 (R0), [V0.D2]; VLD1.P 16(R1), [V1.D2]
#define STORE32 VFCVTN V0.D2, V0.S2; VST1.P [V0.S2], 8(R0)
#define STORE64 VST1.P [V0.D2], 16(R0)

// Round (1-beta)*g first, as in the original mixed path. Build
// sign(c) with two ordered comparisons, giving +0 for either zero.
#define LION_LOOP(LOAD,STORE) \
 loop: \
 LOAD; VLD1 (R2), [V2.D2]; \
 VFMUL V18.D2, V1.D2, V3.D2; VFMLA V2.D2, V16.D2, V3.D2; \
 VFMUL V19.D2, V1.D2, V4.D2; VFMLA V2.D2, V17.D2, V4.D2; \
 VFCMGT V24.D2, V3.D2, V5.D2; VFCMGT V3.D2, V24.D2, V6.D2; \
 VAND V22.B16, V5.B16, V5.B16; VAND V23.B16, V6.B16, V6.B16; \
 VORR V6.B16, V5.B16, V5.B16; \
 VFMLA V0.D2, V21.D2, V5.D2; VFMLS V5.D2, V20.D2, V0.D2; \
 WORD $0x4e60e407; /* FCMEQ V7.2D, V0.2D, V0.2D */ \
 WORD $0x4e64e488; /* FCMEQ V8.2D, V4.2D, V4.2D */ \
 VAND V8.B16, V7.B16, V7.B16; \
 WORD $0x6e31a8e7; /* UMINV B7, V7.16B */ \
 VMOV V7.B[0], R5; CBZ R5, done; \
 STORE; VST1.P [V4.D2], 16(R2); \
 ADD $2, R4, R4; CMP R3, R4; BLT loop; \
 done: MOVD R4, done+80(FP); RET

TEXT ·lionMixed32NEON(SB), NOSPLIT, $0-88
 LION_ARGS
 LION_LOOP(LOAD32,STORE32)

TEXT ·lionMixed64NEON(SB), NOSPLIT, $0-88
 LION_ARGS
 LION_LOOP(LOAD64,STORE64)
