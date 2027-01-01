#include "textflag.h"

// FCVTN quiets NaNs and preserves their sign with the default FPCR.
// Clear only the nine payload bits below the quiet bit on NaN lanes.
#define CANONICAL(X,Y) \
 VSHL $1, X.H8, Y.H8; \
 VCMHI V16.H8, Y.H8, Y.H8; \
 VAND V17.B16, Y.B16, Y.B16; \
 VBIC Y.B16, X.B16, X.B16

TEXT ·narrowF16Blocks(SB), NOSPLIT, $0-32
 MRS FPCR, R4
 // Leave non-default rounding, flush modes and exception traps to Go.
 CBNZ R4, scalar
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD count+16(FP), R2
 MOVD R2, done+24(FP)
 MOVD $0xf800, R3
 VDUP R3, V16.H8
 MOVD $0x01ff, R3
 VDUP R3, V17.H8
f16:
 VLD1.P 64(R1), [V4.S4,V5.S4,V6.S4,V7.S4]
 WORD $0x0e216880 // FCVTN V0.4H, V4.4S
 WORD $0x4e2168a0 // FCVTN2 V0.8H, V5.4S
 WORD $0x0e2168c1 // FCVTN V1.4H, V6.4S
 WORD $0x4e2168e1 // FCVTN2 V1.8H, V7.4S
 CANONICAL(V0,V2)
 CANONICAL(V1,V3)
 VST1.P [V0.H8,V1.H8], 32(R0)
 SUBS $16, R2, R2
 BNE f16
 RET
scalar:
 MOVD ZR, done+24(FP)
 RET

// Requires FEAT_BF16. The default FPCR selects round-to-nearest-even
// and keeps subnormals and the high payload bits of quieted NaNs.
TEXT ·narrowBF16Native(SB), NOSPLIT, $0-25
	MRS FPCR, R4
	CBNZ R4, fallback
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD count+16(FP), R2
convert:
	VLD1.P 64(R1), [V4.S4,V5.S4,V6.S4,V7.S4]
	WORD $0x0ea16880 // BFCVTN V0.4H, V4.4S
	WORD $0x4ea168a0 // BFCVTN2 V0.8H, V5.4S
	WORD $0x0ea168c1 // BFCVTN V1.4H, V6.4S
	WORD $0x4ea168e1 // BFCVTN2 V1.8H, V7.4S
	VST1.P [V0.H8,V1.H8], 32(R0)
	SUBS $16, R2
	BNE convert
	MOVD $1, R3
	MOVB R3, ok+24(FP)
	RET
fallback:
	MOVB ZR, ok+24(FP)
	RET
