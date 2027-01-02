#include "textflag.h"

// Sum independent channels in input order. Narrow after every row,
// including the first addition to positive zero. The widening pair
// is FCVTL/FCVTL2 for FP16 and SHLL/SHLL2 for BF16.
#define WIDEN(BASE) \
 WORD $(BASE | (8<<5) | 0); WORD $(BASE | 0x40000000 | (8<<5) | 1); \
 WORD $(BASE | (9<<5) | 2); WORD $(BASE | 0x40000000 | (9<<5) | 3); \
 WORD $(BASE | (10<<5) | 4); WORD $(BASE | 0x40000000 | (10<<5) | 5); \
 WORD $(BASE | (11<<5) | 6); WORD $(BASE | 0x40000000 | (11<<5) | 7)

// FCVTN or BFCVTN followed by the corresponding upper-half instruction.
#define NARROW(BASE) \
 WORD $(BASE | (0<<5) | 8); WORD $(BASE | 0x40000000 | (1<<5) | 8); \
 WORD $(BASE | (2<<5) | 9); WORD $(BASE | 0x40000000 | (3<<5) | 9)

#define SUM_ROWS(W,N,INF) \
 MRS FPCR,R5; CBNZ R5,fallback; \
 MOVD dst+0(FP),R0; MOVD src+8(FP),R1; MOVD rows+16(FP),R2; \
 MOVD cols+24(FP),R3; MOVD n+32(FP),R4; \
 VEOR V12.B16,V12.B16,V12.B16; \
 columns: MOVD R2,R5; MOVD R1,R6; \
 VEOR V8.B16,V8.B16,V8.B16; VEOR V9.B16,V9.B16,V9.B16; \
 row: VLD1 (R6),[V10.H8,V11.H8]; ADD R3<<1,R6,R6; \
 WIDEN(W); \
 VFADD V4.S4,V0.S4,V0.S4; VFADD V5.S4,V1.S4,V1.S4; \
 VFADD V6.S4,V2.S4,V2.S4; VFADD V7.S4,V3.S4,V3.S4; \
 NARROW(N); SUBS $1,R5,R5; BNE row; \
 VSHL $1,V8.H8,V10.H8; VSHL $1,V9.H8,V11.H8; \
 VUMAX V10.H8,V12.H8,V12.H8; VUMAX V11.H8,V12.H8,V12.H8; \
 VST1.P [V8.H8,V9.H8],32(R0); ADD $32,R1,R1; \
 SUBS $16,R4,R4; BNE columns; \
 VUMAXV V12.H8,V12; VMOV V12.H[0],R5; MOVD $INF,R6; \
 CMP R6,R5; BHI fallback; MOVD $1,R5; MOVB R5,ok+40(FP); RET; \
 fallback: MOVB ZR,ok+40(FP); RET

// Keep the sum in V14/V15. Narrow the product and running sum separately
// on every row. Replay exceptional ranges through the original kernels.
#define PROD_HALF(W,N,INF) \
 MRS FPCR,R5; CBNZ R5,fallback; \
 MOVD dst+0(FP),R0; MOVD grad+8(FP),R1; MOVD x+16(FP),R2; \
 MOVD rows+24(FP),R3; MOVD cols+32(FP),R4; MOVD n+40(FP),R5; \
 VEOR V12.B16,V12.B16,V12.B16; \
 columns: MOVD R3,R6; MOVD R1,R7; MOVD R2,R8; \
 VEOR V14.B16,V14.B16,V14.B16; VEOR V15.B16,V15.B16,V15.B16; \
 row: VLD1 (R7),[V8.H8,V9.H8]; ADD R4<<1,R7,R7; \
 VLD1 (R8),[V10.H8,V11.H8]; ADD R4<<1,R8,R8; \
 WIDEN(W); \
 WORD $0x6e24dc00; WORD $0x6e25dc21; WORD $0x6e26dc42; WORD $0x6e27dc63; \
 NARROW(N); VMOV V14.B16,V10.B16; VMOV V15.B16,V11.B16; WIDEN(W); \
 VFADD V0.S4,V4.S4,V0.S4; VFADD V1.S4,V5.S4,V1.S4; \
 VFADD V2.S4,V6.S4,V2.S4; VFADD V3.S4,V7.S4,V3.S4; \
 NARROW(N); VMOV V8.B16,V14.B16; VMOV V9.B16,V15.B16; \
 SUBS $1,R6,R6; BNE row; \
 VSHL $1,V8.H8,V10.H8; VSHL $1,V9.H8,V11.H8; \
 VUMAX V10.H8,V12.H8,V12.H8; VUMAX V11.H8,V12.H8,V12.H8; \
 VST1.P [V8.H8,V9.H8],32(R0); ADD $32,R1,R1; ADD $32,R2,R2; \
 SUBS $16,R5,R5; BNE columns; \
 VUMAXV V12.H8,V12; VMOV V12.H[0],R5; MOVD $INF,R6; \
 CMP R6,R5; BHI fallback; MOVD $1,R5; MOVB R5,ok+48(FP); RET; \
 fallback: MOVB ZR,ok+48(FP); RET

TEXT ·sumRowsF16(SB),NOSPLIT,$0-41
 SUM_ROWS(0x0e217800,0x0e216800,0xf800)

TEXT ·sumRowsBF16(SB),NOSPLIT,$0-41
 SUM_ROWS(0x2e613800,0x0ea16800,0xff00)

TEXT ·productRowsF16(SB),NOSPLIT,$0-49
 PROD_HALF(0x0e217800,0x0e216800,0xf800)

TEXT ·productRowsBF16(SB),NOSPLIT,$0-49
 PROD_HALF(0x2e613800,0x0ea16800,0xff00)
