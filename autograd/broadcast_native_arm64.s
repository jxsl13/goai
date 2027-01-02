#include "textflag.h"

// Four vectors of independent accumulators. Walk rows in their
// original order, beginning with positive zero in every lane.
#define SUM_NATIVE(T,SHIFT,WIDTH) \
 MOVD dst+0(FP),R0; MOVD src+8(FP),R1; MOVD rows+16(FP),R2; \
 MOVD cols+24(FP),R3; MOVD n+32(FP),R4; LSL $SHIFT,R3,R3; \
 columns: MOVD R2,R5; MOVD R1,R6; \
 VEOR V0.B16,V0.B16,V0.B16; VEOR V1.B16,V1.B16,V1.B16; \
 VEOR V2.B16,V2.B16,V2.B16; VEOR V3.B16,V3.B16,V3.B16; \
 row: VLD1 (R6),[V4.B16,V5.B16,V6.B16,V7.B16]; ADD R3,R6,R6; \
 VFADD V4.T,V0.T,V0.T; VFADD V5.T,V1.T,V1.T; \
 VFADD V6.T,V2.T,V2.T; VFADD V7.T,V3.T,V3.T; \
 SUBS $1,R5,R5; BNE row; \
 VST1.P [V0.B16,V1.B16,V2.B16,V3.B16],64(R0); ADD $64,R1,R1; \
 SUBS $WIDTH,R4,R4; BNE columns; RET

// Round the product before addition, exactly like storing a Mul tensor.
#define PROD_NATIVE(T,SHIFT,WIDTH,MUL) \
 MOVD dst+0(FP),R0; MOVD grad+8(FP),R1; MOVD x+16(FP),R2; \
 MOVD rows+24(FP),R3; MOVD cols+32(FP),R4; MOVD n+40(FP),R5; LSL $SHIFT,R4,R4; \
 columns: MOVD R3,R6; MOVD R1,R7; MOVD R2,R8; \
 VEOR V0.B16,V0.B16,V0.B16; VEOR V1.B16,V1.B16,V1.B16; \
 VEOR V2.B16,V2.B16,V2.B16; VEOR V3.B16,V3.B16,V3.B16; \
 row: VLD1 (R7),[V4.B16,V5.B16,V6.B16,V7.B16]; ADD R4,R7,R7; \
 VLD1 (R8),[V8.B16,V9.B16,V10.B16,V11.B16]; ADD R4,R8,R8; \
 WORD $(MUL | (8<<16) | (4<<5) | 4); WORD $(MUL | (9<<16) | (5<<5) | 5); \
 WORD $(MUL | (10<<16) | (6<<5) | 6); WORD $(MUL | (11<<16) | (7<<5) | 7); \
 VFADD V4.T,V0.T,V0.T; VFADD V5.T,V1.T,V1.T; \
 VFADD V6.T,V2.T,V2.T; VFADD V7.T,V3.T,V3.T; \
 SUBS $1,R6,R6; BNE row; \
 VST1.P [V0.B16,V1.B16,V2.B16,V3.B16],64(R0); ADD $64,R1,R1; ADD $64,R2,R2; \
 SUBS $WIDTH,R5,R5; BNE columns; RET

TEXT ·sumRowsF32(SB),NOSPLIT,$0-40
 SUM_NATIVE(S4,2,16)

TEXT ·sumRowsF64(SB),NOSPLIT,$0-40
 SUM_NATIVE(D2,3,8)

TEXT ·productRowsF32(SB),NOSPLIT,$0-48
 PROD_NATIVE(S4,2,16,0x6e20dc00)

TEXT ·productRowsF64(SB),NOSPLIT,$0-48
 PROD_NATIVE(D2,3,8,0x6e60dc00)
