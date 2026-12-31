//go:build !purego && !race

#include "textflag.h"

#define STORE_FOUR() \
	VUADDLV V0.B16, V0; \
	VUADDLV V1.B16, V1; \
	VUADDLV V2.B16, V2; \
	VUADDLV V3.B16, V3; \
	FMOVS F0, (R0); \
	FMOVS F1, 4(R0); \
	FMOVS F2, 8(R0); \
	FMOVS F3, 12(R0); \
	ADD $16, R0; \
	SUBS $4, R3

#define COUNT(V, Q) \
	VEOR Q.B16, V.B16, V.B16; \
	VCNT V.B16, V.B16

// Four reductions per row. The first two stay in byte lanes since
// even the 512-bit loop reaches at most 4*32 = 128 in each lane.
#define STORE_SHORT() \
	VADDP V1.B16, V0.B16, V0.B16; \
	VADDP V3.B16, V2.B16, V2.B16; \
	VADDP V2.B16, V0.B16, V0.B16; \
	STORE_WORDS()

// UADDLP V2.8H, V0.16B then UADDLP V3.4S, V2.8H.
#define STORE_WORDS() \
	WORD $0x6e202802; \
	WORD $0x6e602843; \
	VST1.P [V3.S4], 16(R0); \
	SUBS $4, R3

// Four consecutive training rows share each 128-bit query load.
// count is a positive multiple of four and chunks is in [1,31].
// A zero chunk count denotes one 64-bit word per row.
TEXT ·binaryFour(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD codes+8(FP), R1
	MOVD q+16(FP), R2
	MOVD count+24(FP), R3
	MOVD chunks+32(FP), R4
	CBZ R4, word
	CMP $1, R4
	BEQ one
	CMP $2, R4
	BEQ two
	CMP $4, R4
	BEQ four
rows:
	ADD R4<<4, R1, R5
	ADD R4<<4, R5, R6
	ADD R4<<4, R6, R7
	MOVD R2, R8
	MOVD R4, R9
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
chunks:
	VLD1.P 16(R8), [V4.B16]
	VLD1.P 16(R1), [V5.B16]
	VLD1.P 16(R5), [V6.B16]
	VLD1.P 16(R6), [V7.B16]
	VLD1.P 16(R7), [V8.B16]
	VEOR V4.B16, V5.B16, V5.B16
	VEOR V4.B16, V6.B16, V6.B16
	VEOR V4.B16, V7.B16, V7.B16
	VEOR V4.B16, V8.B16, V8.B16
	VCNT V5.B16, V5.B16
	VCNT V6.B16, V6.B16
	VCNT V7.B16, V7.B16
	VCNT V8.B16, V8.B16
	VADD V5.B16, V0.B16, V0.B16
	VADD V6.B16, V1.B16, V1.B16
	VADD V7.B16, V2.B16, V2.B16
	VADD V8.B16, V3.B16, V3.B16
	SUBS $1, R9
	BNE chunks
	MOVD R7, R1
	STORE_FOUR()
	BNE rows
	RET

one:
	VLD1 (R2), [V16.B16]
oneLoop:
	VLD1.P 64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	COUNT(V0, V16)
	COUNT(V1, V16)
	COUNT(V2, V16)
	COUNT(V3, V16)
	STORE_SHORT()
	BNE oneLoop
	RET

two:
	VLD1 (R2), [V16.B16, V17.B16]
twoLoop:
	VLD1.P 64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P 64(R1), [V4.B16, V5.B16, V6.B16, V7.B16]
	COUNT(V0, V16)
	COUNT(V1, V17)
	COUNT(V2, V16)
	COUNT(V3, V17)
	COUNT(V4, V16)
	COUNT(V5, V17)
	COUNT(V6, V16)
	COUNT(V7, V17)
	VADD V1.B16, V0.B16, V0.B16
	VADD V3.B16, V2.B16, V1.B16
	VADD V5.B16, V4.B16, V2.B16
	VADD V7.B16, V6.B16, V3.B16
	STORE_SHORT()
	BNE twoLoop
	RET

#define ROW512(D) \
	VLD1.P 64(R1), [V4.B16, V5.B16, V6.B16, V7.B16]; \
	COUNT(V4, V16); \
	COUNT(V5, V17); \
	COUNT(V6, V18); \
	COUNT(V7, V19); \
	VADD V5.B16, V4.B16, V4.B16; \
	VADD V7.B16, V6.B16, V6.B16; \
	VADD V6.B16, V4.B16, D.B16

four:
	VLD1 (R2), [V16.B16, V17.B16, V18.B16, V19.B16]
fourLoop:
	ROW512(V0)
	ROW512(V1)
	ROW512(V2)
	ROW512(V3)
	STORE_SHORT()
	BNE fourLoop
	RET

// Pairwise addition collapses the byte counts of each 64-bit row
// into its own 32-bit lane before the final horizontal additions.
word:
	VLD1R (R2), [V16.D2]
wordLoop:
	VLD1.P 32(R1), [V0.B16, V1.B16]
	COUNT(V0, V16)
	COUNT(V1, V16)
	VADDP V1.B16, V0.B16, V0.B16
	STORE_WORDS()
	BNE wordLoop
	RET

// A zero of either sign has zero magnitude. Test for positive one
// using all 64 bits, so nonbinary values never enter the index.
#define CHECK(X, Z) \
	VSHL $1, X.D2, Z.D2; \
	VCMEQ V30.D2, X.D2, X.D2; \
	VCMEQ V31.D2, Z.D2, Z.D2; \
	VORR X.B16, Z.B16, Z.B16

// Pack 16 features per step, reducing the validation masks across
// the whole row. count is a positive multiple of 64.
TEXT ·packBits16(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD count+16(FP), R2
	MOVD $0x3ff0000000000000, R3
	VDUP R3, V30.D2
	MOVD $0x8040201008040201, R3
	VDUP R3, V29.D2
	VEOR V31.B16, V31.B16, V31.B16
	VCMEQ V31.D2, V31.D2, V28.D2
pack:
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	CHECK(V0, V8)
	CHECK(V1, V9)
	CHECK(V2, V10)
	CHECK(V3, V11)
	CHECK(V4, V12)
	CHECK(V5, V13)
	CHECK(V6, V14)
	CHECK(V7, V15)
	VAND V9.B16, V8.B16, V8.B16
	VAND V11.B16, V10.B16, V10.B16
	VAND V13.B16, V12.B16, V12.B16
	VAND V15.B16, V14.B16, V14.B16
	VAND V10.B16, V8.B16, V8.B16
	VAND V14.B16, V12.B16, V12.B16
	VAND V12.B16, V8.B16, V8.B16
	VAND V8.B16, V28.B16, V28.B16
	VUZP1 V1.S4, V0.S4, V0.S4
	VUZP1 V3.S4, V2.S4, V2.S4
	VUZP1 V5.S4, V4.S4, V4.S4
	VUZP1 V7.S4, V6.S4, V6.S4
	VUZP1 V2.H8, V0.H8, V0.H8
	VUZP1 V6.H8, V4.H8, V4.H8
	VUZP1 V4.B16, V0.B16, V0.B16
	VAND V29.B16, V0.B16, V0.B16
	VADDP V0.B16, V0.B16, V0.B16
	VADDP V0.B16, V0.B16, V0.B16
	VADDP V0.B16, V0.B16, V0.B16
	VMOV V0.D[0], R4
	MOVH.P R4, 2(R0)
	SUBS $16, R2
	BNE pack
	VMOV V28.D[0], R3
	VMOV V28.D[1], R4
	AND R3, R4, R3
	MOVD R3, ret+24(FP)
	RET
