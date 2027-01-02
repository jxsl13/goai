#include "textflag.h"

// Pack feature-major matrix rows directly from 16-bit words to FP64.
// FCVTL for FP16 or SHLL for BF16, then a lossless FP32 to FP64 widen.
// NaN products are replayed from the original operands at output.
#define PACK_ROWS(BASE) \
 MRS FPCR,R5; CBNZ R5,fallback; \
 MOVD dst+0(FP),R0; MOVD src+8(FP),R1; MOVD width+16(FP),R2; \
 MOVD k+24(FP),R3; MOVD stride+32(FP),R4; \
 row: MOVD R1,R5; MOVD R2,R6; ADD R4<<1,R1,R1; \
 col: VLD1.P 32(R5),[V0.H8,V1.H8]; \
 WORD $(BASE | 2); WORD $(BASE | 0x40000000 | 3); \
 WORD $(BASE | (1<<5) | 4); WORD $(BASE | 0x40000000 | (1<<5) | 5); \
 VFCVTL V2.S2,V8.D2; VFCVTL2 V2.S4,V9.D2; \
 VFCVTL V3.S2,V10.D2; VFCVTL2 V3.S4,V11.D2; \
 VFCVTL V4.S2,V12.D2; VFCVTL2 V4.S4,V13.D2; \
 VFCVTL V5.S2,V14.D2; VFCVTL2 V5.S4,V15.D2; \
 VST1.P [V8.D2,V9.D2,V10.D2,V11.D2],64(R0); \
 VST1.P [V12.D2,V13.D2,V14.D2,V15.D2],64(R0); \
 SUBS $16,R6,R6; BNE col; SUBS $1,R3,R3; BNE row; \
 MOVD $1,R5; MOVB R5,ok+40(FP); RET; \
 fallback: MOVB ZR,ok+40(FP); RET

TEXT ·packHalfRowsF16(SB),NOSPLIT,$0-41
 PACK_ROWS(0x0e217800)

TEXT ·packHalfRowsBF16(SB),NOSPLIT,$0-41
 PACK_ROWS(0x2e613800)
