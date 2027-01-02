#include "textflag.h"

// Four vectors per iteration. FMUL keeps the matrix as its first
// operand. Both dimensions are positive and rows have no partial tail.
#define MUL_ROWS(SHIFT,BASE) \
 MOVD dst+0(FP),R0; MOVD x+8(FP),R1; MOVD scale+16(FP),R2; \
 MOVD rows+24(FP),R3; MOVD cols+32(FP),R4; LSR $SHIFT,R4,R4; \
 row: MOVD R2,R5; MOVD R4,R6; \
 cols: VLD1.P 64(R1),[V0.B16,V1.B16,V2.B16,V3.B16]; \
 VLD1.P 64(R5),[V4.B16,V5.B16,V6.B16,V7.B16]; \
 WORD $(BASE | (4<<16)); WORD $(BASE | (5<<16) | (1<<5) | 1); \
 WORD $(BASE | (6<<16) | (2<<5) | 2); WORD $(BASE | (7<<16) | (3<<5) | 3); \
 VST1.P [V0.B16,V1.B16,V2.B16,V3.B16],64(R0); \
 SUBS $1,R6,R6; BNE cols; SUBS $1,R3,R3; BNE row; RET

TEXT ·mulRowsF32(SB),NOSPLIT,$0-40
 MUL_ROWS(4,0x6e20dc00)

TEXT ·mulRowsF64(SB),NOSPLIT,$0-40
 MUL_ROWS(3,0x6e60dc00)
