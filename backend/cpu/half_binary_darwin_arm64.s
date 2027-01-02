#include "textflag.h"

// FCVTL/FCVTL2 for IEEE half, SHLL/SHLL2 for bfloat16.
#define WIDEN(BASE) \
 WORD $(BASE | (8<<5) | 0); WORD $(BASE | 0x40000000 | (8<<5) | 1); \
 WORD $(BASE | (9<<5) | 2); WORD $(BASE | 0x40000000 | (9<<5) | 3); \
 WORD $(BASE | (10<<5) | 4); WORD $(BASE | 0x40000000 | (10<<5) | 5); \
 WORD $(BASE | (11<<5) | 6); WORD $(BASE | 0x40000000 | (11<<5) | 7)

// FCVTN or BFCVTN, preserving sign and rounding to nearest even.
#define NARROW(BASE) \
 WORD $(BASE | (0<<5) | 8); WORD $(BASE | 0x40000000 | (1<<5) | 8); \
 WORD $(BASE | (2<<5) | 9); WORD $(BASE | 0x40000000 | (3<<5) | 9)

#define ADD \
 VFADD V4.S4,V0.S4,V0.S4; VFADD V5.S4,V1.S4,V1.S4; \
 VFADD V6.S4,V2.S4,V2.S4; VFADD V7.S4,V3.S4,V3.S4
#define MUL \
 WORD $0x6e24dc00; WORD $0x6e25dc21; WORD $0x6e26dc42; WORD $0x6e27dc63

#define LOOP(W,N,OP) \
 VLD1.P 32(R1),[V8.H8,V9.H8]; VLD1.P 32(R2),[V10.H8,V11.H8]; \
 WIDEN(W); OP; NARROW(N); \
 VSHL $1,V8.H8,V10.H8; VSHL $1,V9.H8,V11.H8; \
 VUMAX V10.H8,V12.H8,V12.H8; VUMAX V11.H8,V13.H8,V13.H8; \
 VST1.P [V8.H8,V9.H8],32(R0); SUBS $16,R3,R3

// Check the maximum unsigned magnitude once per range. A value
// larger than infinity requires the scalar NaN conversion rules.
#define BINARY(W,N,INF) \
 MRS FPCR,R5; CBNZ R5,fallback; \
 MOVD dst+0(FP),R0; MOVD a+8(FP),R1; MOVD b+16(FP),R2; \
 MOVD n+24(FP),R7; MOVD rows+32(FP),R8; MOVBU mul+40(FP),R4; MOVD R2,R9; \
 VEOR V12.B16,V12.B16,V12.B16; VEOR V13.B16,V13.B16,V13.B16; \
 row: MOVD R9,R2; MOVD R7,R3; CBZ R4,add; \
 product: LOOP(W,N,MUL); BNE product; B next; \
 add: LOOP(W,N,ADD); BNE add; \
 next: SUBS $1,R8,R8; BNE row; VUMAX V12.H8,V13.H8,V12.H8; VUMAXV V12.H8,V12; \
 VMOV V12.H[0],R5; MOVD $INF,R6; CMP R6,R5; BHI fallback; \
 MOVD $1,R5; MOVB R5,ok+48(FP); RET; \
 fallback: MOVB ZR,ok+48(FP); RET

TEXT ·halfF16NEON(SB),NOSPLIT,$0-49
 BINARY(0x0e217800,0x0e216800,0xf800)

TEXT ·halfBF16NEON(SB),NOSPLIT,$0-49
 BINARY(0x2e613800,0x0ea16800,0xff00)
