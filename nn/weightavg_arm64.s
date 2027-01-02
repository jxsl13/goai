#include "textflag.h"
#include "go_asm.h"

#define LOAD32 \
 VLD1.P 32(R1),[V8.S4,V9.S4]; \
 VFCVTL V8.S2,V0.D2; VFCVTL2 V8.S4,V1.D2; \
 VFCVTL V9.S2,V2.D2; VFCVTL2 V9.S4,V3.D2
#define LOAD64 VLD1.P 64(R1),[V0.D2,V1.D2,V2.D2,V3.D2]
#define STORE VST1.P [V0.D2,V1.D2,V2.D2,V3.D2],64(R0)
#define MUL(D,A,B) WORD $(0x6e60dc00 | (B)<<16 | (A)<<5 | (D))
#define ADD \
 VFADD V0.D2,V4.D2,V0.D2; VFADD V1.D2,V5.D2,V1.D2; \
 VFADD V2.D2,V6.D2,V2.D2; VFADD V3.D2,V7.D2,V3.D2

// Separate FMUL instructions preserve the two FP64 roundings in EMA.
// SWA uses FDIV even when the denominator is shared across lanes.
#define FOLD(LOAD) \
 MOVD dst+0(FP),R0; MOVD src+8(FP),R1; MOVD n+16(FP),R2; \
 MOVBU op+40(FP),R3; CBZ R3,snapshot; \
 FMOVD rate+24(FP),F16; VDUP V16.D[0],V16.D2; \
 CMP $const_foldSWA,R3; BEQ swa; \
 FMOVD other+32(FP),F17; VDUP V17.D[0],V17.D2; \
 ema: \
 LOAD; VLD1 (R0),[V4.D2,V5.D2,V6.D2,V7.D2]; \
 MUL(0,17,0); MUL(1,17,1); MUL(2,17,2); MUL(3,17,3); \
 MUL(4,16,4); MUL(5,16,5); MUL(6,16,6); MUL(7,16,7); \
 ADD; STORE; SUBS $8,R2,R2; BNE ema; RET; \
 swa: \
 LOAD; VLD1 (R0),[V4.D2,V5.D2,V6.D2,V7.D2]; \
 VFSUB V4.D2,V0.D2,V0.D2; VFSUB V5.D2,V1.D2,V1.D2; \
 VFSUB V6.D2,V2.D2,V2.D2; VFSUB V7.D2,V3.D2,V3.D2; \
 VFDIV V16.D2,V0.D2,V0.D2; VFDIV V16.D2,V1.D2,V1.D2; \
 VFDIV V16.D2,V2.D2,V2.D2; VFDIV V16.D2,V3.D2,V3.D2; \
 ADD; STORE; SUBS $8,R2,R2; BNE swa; RET; \
 snapshot: LOAD; STORE; SUBS $8,R2,R2; BNE snapshot; RET

TEXT ·foldF32NEON(SB),NOSPLIT,$0-41
 FOLD(LOAD32)

TEXT ·foldF64NEON(SB),NOSPLIT,$0-41
 FOLD(LOAD64)
