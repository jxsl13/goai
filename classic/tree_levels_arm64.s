//go:build !purego && !race

#include "textflag.h"
#include "go_asm.h"

// Each lane keeps its input pointer and a path relative to the
// current level. HI takes the right child on greater or unordered.
#define STEP(ROW, PATH) \
 ADD PATH<<4, R25, R22; \
 MOVWU forestNode_feature(R22), R23; \
 FMOVD forestNode_value(R22), F0; \
 FMOVD (ROW)(R23<<3), F1; \
 FCMPD F0, F1; \
 CSET HI, R23; \
 ADD PATH<<1, R23, PATH

#define CLASS(PATH, OFF) \
 ADD PATH<<4, R25, R22; \
 FMOVD forestNode_value(R22), F0; \
 FCVTZSD F0, R23; \
 MOVD (R3)(R23<<3), R22; \
 MOVD R22, OFF(R2)

#define VALUE(PATH, OFF) \
 ADD PATH<<4, R25, R22; \
 FMOVD forestNode_value(R22), F0; \
 FMOVD F0, OFF(R2)

// Positive depth and count, count a multiple of eight. Each node is
// 16 bytes. R26 advances the level base by 16, 32, 64, ... bytes.
TEXT ·cartEight(SB), NOSPLIT, $0-56
 MOVD nodes+0(FP), R0
 MOVD rows+8(FP), R1
 MOVD labels+16(FP), R2
 MOVD classes+32(FP), R3
 MOVD count+48(FP), R24
 CBNZ R3, batch
 MOVD values+24(FP), R2
batch:
 MOVD (R1), R5
 MOVD 24(R1), R6
 MOVD 48(R1), R7
 MOVD 72(R1), R8
 MOVD 96(R1), R9
 MOVD 120(R1), R10
 MOVD 144(R1), R11
 MOVD 168(R1), R12
 MOVWU forestNode_feature(R0), R23
 FMOVD forestNode_value(R0), F0
 FMOVD (R5)(R23<<3), F1
 FMOVD (R6)(R23<<3), F2
 FMOVD (R7)(R23<<3), F3
 FMOVD (R8)(R23<<3), F4
 FMOVD (R9)(R23<<3), F5
 FMOVD (R10)(R23<<3), F6
 FMOVD (R11)(R23<<3), F7
 FMOVD (R12)(R23<<3), F8
 FCMPD F0, F1
 CSET HI, R13
 FCMPD F0, F2
 CSET HI, R14
 FCMPD F0, F3
 CSET HI, R15
 FCMPD F0, F4
 CSET HI, R16
 FCMPD F0, F5
 CSET HI, R17
 FCMPD F0, F6
 CSET HI, R19
 FCMPD F0, F7
 CSET HI, R20
 FCMPD F0, F8
 CSET HI, R21
 ADD $16, R0, R25
 MOVD $32, R26
 MOVD depth+40(FP), R4
 SUBS $1, R4
 BEQ leaf
level:
 STEP(R5,R13)
 STEP(R6,R14)
 STEP(R7,R15)
 STEP(R8,R16)
 STEP(R9,R17)
 STEP(R10,R19)
 STEP(R11,R20)
 STEP(R12,R21)
 ADD R26, R25
 LSL $1, R26
 SUBS $1, R4
 BNE level
leaf:
 CBZ R3, regression
 CLASS(R13,0)
 CLASS(R14,8)
 CLASS(R15,16)
 CLASS(R16,24)
 CLASS(R17,32)
 CLASS(R19,40)
 CLASS(R20,48)
 CLASS(R21,56)
 B next
regression:
 VALUE(R13,0)
 VALUE(R14,8)
 VALUE(R15,16)
 VALUE(R16,24)
 VALUE(R17,32)
 VALUE(R19,40)
 VALUE(R20,48)
 VALUE(R21,56)
next:
 ADD $192, R1
 ADD $64, R2
 SUBS $8, R24
 BNE batch
 RET
