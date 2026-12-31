#include "textflag.h"

// Transpose one 32 × 32 tile as a grid of 4 × 4 register blocks.
// Only shuffle bits, including signed zeros and NaN payloads.
TEXT ·transpose32x32(SB), NOSPLIT, $0-32
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD dstStride+16(FP), R2
 MOVD srcStride+24(FP), R3
 LSL $2,R2,R2
 LSL $2,R3,R3
 MOVD $8,R4
outer:
 MOVD R0,R5
 ADD R2,R5,R6
 ADD R2,R6,R7
 ADD R2,R7,R8
 MOVD R1,R9
 MOVD $8,R10
inner:
 ADD R3,R9,R11
 ADD R3,R11,R12
 ADD R3,R12,R13
 VLD1 (R9),[V0.S4]
 VLD1 (R11),[V1.S4]
 VLD1 (R12),[V2.S4]
 VLD1 (R13),[V3.S4]
 VZIP1 V1.S4,V0.S4,V4.S4
 VZIP2 V1.S4,V0.S4,V5.S4
 VZIP1 V3.S4,V2.S4,V6.S4
 VZIP2 V3.S4,V2.S4,V7.S4
 VZIP1 V6.D2,V4.D2,V8.D2
 VZIP2 V6.D2,V4.D2,V9.D2
 VZIP1 V7.D2,V5.D2,V10.D2
 VZIP2 V7.D2,V5.D2,V11.D2
 VST1.P [V8.S4],16(R5)
 VST1.P [V9.S4],16(R6)
 VST1.P [V10.S4],16(R7)
 VST1.P [V11.S4],16(R8)
 ADD R3,R13,R9
 SUBS $1,R10,R10
 BNE inner
 ADD R2<<2,R0,R0
 ADD $16,R1,R1
 SUBS $1,R4,R4
 BNE outer
 RET
