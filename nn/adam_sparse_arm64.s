#include "textflag.h"

// Reduce R2 lines from R1 into R3, including every sign bit.
#define SCAN_ZERO \
	VEOR V4.B16, V4.B16, V4.B16; \
	VEOR V5.B16, V5.B16, V5.B16; \
	VEOR V6.B16, V6.B16, V6.B16; \
	VEOR V7.B16, V7.B16, V7.B16; \
	scan: \
	VLD1.P 64(R1), [V0.S4,V1.S4,V2.S4,V3.S4]; \
	VORR V0.B16,V4.B16,V4.B16; \
	VORR V1.B16,V5.B16,V5.B16; \
	VORR V2.B16,V6.B16,V6.B16; \
	VORR V3.B16,V7.B16,V7.B16; \
	SUBS $1,R2; \
	BNE scan; \
	VORR V4.B16,V5.B16,V4.B16; \
	VORR V6.B16,V7.B16,V6.B16; \
	VORR V4.B16,V6.B16,V4.B16; \
	VMOV V4.D[0],R3; \
	VMOV V4.D[1],R4; \
	ORR R3,R4,R3

// Verify all 256 gradient words are positive zero before touching
// the weights. Any set bit (including a sign bit) requires dense Adam.
TEXT ·adamColdBlock(SB), NOSPLIT, $0-25
	MOVD grad+8(FP), R1
	MOVD $16, R2
	SCAN_ZERO
	CBNZ R3,busy
	MOVD p+0(FP),R0
	FMOVS decay+16(FP),F16
	VDUP V16.S[0],V16.S4
	MOVD $16,R2
scale:
	VLD1 (R0), [V0.S4,V1.S4,V2.S4,V3.S4]
	VFMUL V16.S4,V0.S4,V0.S4
	VFMUL V16.S4,V1.S4,V1.S4
	VFMUL V16.S4,V2.S4,V2.S4
	VFMUL V16.S4,V3.S4,V3.S4
	VST1.P [V0.S4,V1.S4,V2.S4,V3.S4],64(R0)
	SUBS $1,R2
	BNE scale
	MOVD $1,R3
	MOVB R3,ret+24(FP)
	RET
busy:
	MOVB ZR,ret+24(FP)
	RET

// OR every bit in a positive number of 64-byte gradient lines.
TEXT ·adamPositiveZeros(SB), NOSPLIT, $0-17
	MOVD src+0(FP), R1
	MOVD lines+8(FP), R2
	SCAN_ZERO
	CMP $0,R3
	CSET EQ,R3
	MOVB R3,ret+16(FP)
	RET
