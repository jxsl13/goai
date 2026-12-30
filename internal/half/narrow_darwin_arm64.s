#include "textflag.h"

// Canonicalize signed NaNs before FCVTN. Unsigned comparison of the
// shifted input with 2*Inf discards the sign and detects every payload.
#define CANONICAL(X, Y) \
 VSHL $1, X.S4, Y.S4; \
 VCMHI V16.S4, Y.S4, Y.S4; \
 VAND V17.B16, X.B16, V8.B16; \
 VORR V18.B16, V8.B16, V8.B16; \
 VBSL X.B16, V8.B16, Y.B16

TEXT ·narrowF16Blocks(SB), NOSPLIT, $0-32
 MRS FPCR, R4
 // Leave non-default rounding, flush modes and exception traps to Go.
 CBNZ R4, scalar
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD count+16(FP), R2
 MOVD R2, done+24(FP)
 MOVD $0xff000000, R3
 VDUP R3, V16.S4
 MOVD $0x80000000, R3
 VDUP R3, V17.S4
 MOVD $0x7fc00000, R3
 VDUP R3, V18.S4
f16:
 VLD1.P 64(R1), [V0.S4,V1.S4,V2.S4,V3.S4]
 CANONICAL(V0,V4)
 CANONICAL(V1,V5)
 CANONICAL(V2,V6)
 CANONICAL(V3,V7)
 WORD $0x0e216880 // FCVTN V0.4H, V4.4S
 WORD $0x4e2168a0 // FCVTN2 V0.8H, V5.4S
 WORD $0x0e2168c1 // FCVTN V1.4H, V6.4S
 WORD $0x4e2168e1 // FCVTN2 V1.8H, V7.4S
 VST1.P [V0.H8,V1.H8], 32(R0)
 SUBS $16, R2, R2
 BNE f16
 RET
scalar:
 MOVD ZR, done+24(FP)
 RET

// Round finite values to nearest even. NaNs keep their upper bits
// and gain the quiet bit, exactly as in NarrowBF16.
#define ROUND_BF(X, Y) \
 VSHL $1, X.S4, Y.S4; \
 VCMHI V16.S4, Y.S4, Y.S4; \
 VUSHR $16, X.S4, V8.S4; \
 VAND V17.B16, V8.B16, V8.B16; \
 VADD V18.S4, V8.S4, V8.S4; \
 VADD X.S4, V8.S4, V8.S4; \
 VORR V19.B16, X.B16, V9.B16; \
 VBSL V8.B16, V9.B16, Y.B16

TEXT ·narrowBF16Blocks(SB), NOSPLIT, $0-24
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD count+16(FP), R2
 MOVD $0xff000000, R3
 VDUP R3, V16.S4
 MOVD $1, R3
 VDUP R3, V17.S4
 MOVD $0x7fff, R3
 VDUP R3, V18.S4
 MOVD $0x00400000, R3
 VDUP R3, V19.S4
bf16:
 VLD1.P 64(R1), [V0.S4,V1.S4,V2.S4,V3.S4]
 ROUND_BF(V0,V4)
 ROUND_BF(V1,V5)
 ROUND_BF(V2,V6)
 ROUND_BF(V3,V7)
 VUZP2 V5.H8, V4.H8, V0.H8
 VUZP2 V7.H8, V6.H8, V1.H8
 VST1.P [V0.H8,V1.H8], 32(R0)
 SUBS $16, R2, R2
 BNE bf16
 RET
