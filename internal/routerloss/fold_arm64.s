#include "textflag.h"

// Sum sixteen experts across all token rows. Each lane maintains its
// incoming partial sum and visits tokens in ascending order.
TEXT ·fold16(SB), NOSPLIT, $0-32
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD width+16(FP), R2
 MOVD rows+24(FP), R3
 LSL $3, R2, R4
columns:
 MOVD R0, R5
 VLD1.P 64(R5), [V0.D2,V1.D2,V2.D2,V3.D2]
 VLD1 (R5), [V4.D2,V5.D2,V6.D2,V7.D2]
 MOVD R3, R6
 MOVD R1, R7
 ADD $64, R1, R8
tokens:
 VLD1 (R7), [V8.D2,V9.D2,V10.D2,V11.D2]
 VLD1 (R8), [V12.D2,V13.D2,V14.D2,V15.D2]
 VFADD V8.D2,V0.D2,V0.D2
 VFADD V9.D2,V1.D2,V1.D2
 VFADD V10.D2,V2.D2,V2.D2
 VFADD V11.D2,V3.D2,V3.D2
 VFADD V12.D2,V4.D2,V4.D2
 VFADD V13.D2,V5.D2,V5.D2
 VFADD V14.D2,V6.D2,V6.D2
 VFADD V15.D2,V7.D2,V7.D2
 ADD R4,R7,R7
 ADD R4,R8,R8
 SUBS $1,R6,R6
 BNE tokens
 VST1.P [V0.D2,V1.D2,V2.D2,V3.D2],64(R0)
 VST1.P [V4.D2,V5.D2,V6.D2,V7.D2],64(R0)
 ADD $128,R1,R1
 SUBS $16,R2,R2
 BNE columns
 RET
