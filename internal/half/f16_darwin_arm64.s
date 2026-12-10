#include "textflag.h"

// RAW contains four zero-extended binary16 words. Rebase normal exponents
// by 112, preserve the payload for exponent 31, and scale subnormal
// significands by 2^-24. Restore the sign, including for negative zero.
#define EXACT(RAW, OUT) \
	VAND V16.B16, RAW.B16, V7.B16; \
	VSHL $13, V7.S4, V8.S4; \
	VADD V17.S4, V8.S4, V8.S4; \
	VCMHI V18.S4, V7.S4, V9.S4; \
	VAND V19.B16, V9.B16, V9.B16; \
	VORR V9.B16, V8.B16, V8.B16; \
	WORD $0x6f28e4ec; /* ucvtf v12.4s, v7.4s, #24 */ \
	VCMHI V7.S4, V20.S4, OUT.S4; \
	VBSL V8.B16, V12.B16, OUT.B16; \
	VSHL $16, RAW.S4, V9.S4; \
	VAND V21.B16, V9.B16, V9.B16; \
	VORR V9.B16, OUT.B16, OUT.B16

TEXT ·widenF16Blocks(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD $0x7fff, R4
	VDUP R4, V16.S4
	MOVD $0x38000000, R4
	VDUP R4, V17.S4
	MOVD $0x7bff, R4
	VDUP R4, V18.S4
	MOVD $0x7f800000, R4
	VDUP R4, V19.S4
	MOVD $0x400, R4
	VDUP R4, V20.S4
	MOVD $0x80000000, R4
	VDUP R4, V21.S4
// Test 32 words together. For a normal binary16 value the unsigned
// difference (magnitude - 0x0400) is at most 0x77ff.
	MOVD $0x7fff, R4
	VDUP R4, V22.H8
	MOVD $0x400, R4
	VDUP R4, V23.H8
	MOVD $0x77ff, R4
loop:
	CMP $4, R2
	BLO tail
	VLD1 (R1), [V24.H8, V25.H8, V26.H8, V27.H8]
	VAND V22.B16, V24.B16, V0.B16
	VSUB V23.H8, V0.H8, V0.H8
	VAND V22.B16, V25.B16, V1.B16
	VSUB V23.H8, V1.H8, V1.H8
	VAND V22.B16, V26.B16, V2.B16
	VSUB V23.H8, V2.H8, V2.H8
	VAND V22.B16, V27.B16, V3.B16
	VSUB V23.H8, V3.H8, V3.H8
	VUMAX V1.H8, V0.H8, V0.H8
	VUMAX V3.H8, V2.H8, V2.H8
	VUMAX V2.H8, V0.H8, V0.H8
	VUMAXV V0.H8, V0
	VMOV V0.H[0], R5
	CMP R4, R5
	BHI special
	WORD $0xe217b00 // fcvtl v0.4s, v24.4h
	WORD $0x4e217b01 // fcvtl2 v1.4s, v24.8h
	WORD $0xe217b22 // fcvtl v2.4s, v25.4h
	WORD $0x4e217b23 // fcvtl2 v3.4s, v25.8h
	WORD $0xe217b44 // fcvtl v4.4s, v26.4h
	WORD $0x4e217b45 // fcvtl2 v5.4s, v26.8h
	WORD $0xe217b66 // fcvtl v6.4s, v27.4h
	WORD $0x4e217b67 // fcvtl2 v7.4s, v27.8h
	VST1.P [V0.S4,V1.S4,V2.S4,V3.S4], 64(R0)
	VST1.P [V4.S4,V5.S4,V6.S4,V7.S4], 64(R0)
	ADD $64, R1
	SUBS $4, R2
	BNE loop
	RET
tail:
	MOVD R2, R6
	B exact
special:
	MOVD $4, R6
exact:
	VLD1.P 16(R1), [V0.H8]
	VUSHLL $0, V0.H4, V1.S4
	VUSHLL2 $0, V0.H8, V2.S4
	EXACT(V1, V5)
	EXACT(V2, V6)
	VST1.P [V5.S4, V6.S4], 32(R0)
	SUB $1, R2
	SUBS $1, R6
	BNE exact
	CBNZ R2, loop
	RET
