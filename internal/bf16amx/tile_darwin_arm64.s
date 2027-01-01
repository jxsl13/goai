#include "textflag.h"

#define TRANSPOSE_BF16_4X4(a, b, c, d, f0, f1, f2, f3) \
    VZIP1 b.H4, a.H4, V12.H4; \
    VZIP2 b.H4, a.H4, V13.H4; \
    VZIP1 d.H4, c.H4, V14.H4; \
    VZIP2 d.H4, c.H4, V15.H4; \
    VZIP1 V14.S2, V12.S2, f0.S2; \
    VZIP2 V14.S2, V12.S2, f1.S2; \
    VZIP1 V15.S2, V13.S2, f2.S2; \
    VZIP2 V15.S2, V13.S2, f3.S2

TEXT ·packBF16AMXFourColumns(SB), NOSPLIT, $0-24
	MOVD packed+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD k+16(FP), R3
	LSL $1, R3, R4
	LSR $2, R3, R3
	ADD R4, R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
bf16_amx_pack:
	VLD1.P 8(R1), [V4.H4]
	VLD1.P 8(R5), [V5.H4]
	VLD1.P 8(R6), [V6.H4]
	VLD1.P 8(R7), [V7.H4]
	TRANSPOSE_BF16_4X4(V4, V5, V6, V7, V16, V17, V18, V19)
	WORD $0x2e613a14 // shll v20.4s, v16.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	VST1 [V21.D2, V22.D2], (R0)
	ADD $256, R0, R0
	WORD $0x2e613a34 // shll v20.4s, v17.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	VST1 [V21.D2, V22.D2], (R0)
	ADD $256, R0, R0
	WORD $0x2e613a54 // shll v20.4s, v18.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	VST1 [V21.D2, V22.D2], (R0)
	ADD $256, R0, R0
	WORD $0x2e613a74 // shll v20.4s, v19.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	VST1 [V21.D2, V22.D2], (R0)
	ADD $256, R0, R0
	SUBS $1, R3, R3
	BNE bf16_amx_pack
	RET

#define BF16_AMX_NOP3 WORD $0xD503201F; WORD $0xD503201F; WORD $0xD503201F
#define BF16_AMX_SET BF16_AMX_NOP3; WORD $0x00201220
#define BF16_AMX_CLR BF16_AMX_NOP3; WORD $0x00201221
// LDZ and STZ use identical descriptors. Reload the previous
// 16 × 32 partial result in exactly the bank order used to store it.
#define BF16_AMX_LOAD_BANK ORR R7, R2, R8; WORD $0x00201088; ADD R19, R7, R7; ADD $64, R2, R2
#define BF16_AMX_STORE_BANK ORR R7, R2, R8; WORD $0x002010A8; ADD R19, R7, R7; ADD $64, R2, R2

#define BF16_AMX_TRANSFER(BANK, UPPER, LOWER) \
	MOVD $0x0100000000000000, R19; \
	MOVD $0x0400000000000000, R20; \
	MOVD $0, R7; \
	MOVD $8, R6; \
	UPPER: \
	BANK; \
	BANK; \
	BANK; \
	BANK; \
	ADD R20, R7, R7; \
	ADD R4, R2, R2; \
	SUBS $1, R6, R6; \
	BNE UPPER; \
	MOVD R20, R7; \
	MOVD $8, R6; \
	LOWER: \
	BANK; \
	BANK; \
	BANK; \
	BANK; \
	ADD R20, R7, R7; \
	ADD R4, R2, R2; \
	SUBS $1, R6, R6; \
	BNE LOWER

#define BF16_AMX_SETUP \
	LSL $3, R4, R4; \
	SUB $256, R4, R4; \
	ORR $0x4000000000000000, R0, R0; \
	ORR $0x5000000000000000, R1, R1; \
	MOVD $0x00000000, R10; \
	MOVD $0x00110000, R11; \
	MOVD $0x00220000, R12; \
	MOVD $0x00330000, R13; \
	MOVD $0x00400040, R14; \
	MOVD $0x00510040, R15; \
	MOVD $0x00620040, R16; \
	MOVD $0x00730040, R17

// X has four packed eight-column vectors and Y has two eight-row
// vectors. The eight FP64 banks visit features in ascending order.
#define BF16_AMX_PRODUCTS(LEFT, STEP) \
	bf16_amx_features: \
	WORD $0x00201020; \
	WORD $0x00201001; \
	WORD $0x0020114a; \
	WORD $0x0020114b; \
	WORD $0x0020114c; \
	WORD $0x0020114d; \
	WORD $0x0020114e; \
	WORD $0x0020114f; \
	WORD $0x00201150; \
	WORD $0x00201151; \
	ADD LEFT, R0, R0; \
	ADD STEP, R1, R1; \
	SUBS $1, R3, R3; \
	BNE bf16_amx_features

TEXT ·TileF64(SB), NOSPLIT, $0-40
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD stride+32(FP), R4
	BF16_AMX_SETUP
	BF16_AMX_SET
	BF16_AMX_PRODUCTS($128, $256)
	BF16_AMX_TRANSFER(BF16_AMX_STORE_BANK, storeUpper, storeLower)
	BF16_AMX_CLR
	RET

TEXT ·TileF64Add(SB), NOSPLIT, $0-40
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD stride+32(FP), R4
	BF16_AMX_SETUP
	MOVD R2, R5
	BF16_AMX_SET
	BF16_AMX_TRANSFER(BF16_AMX_LOAD_BANK, loadUpper, loadLower)
	MOVD R5, R2
	BF16_AMX_PRODUCTS($128, $256)
	BF16_AMX_TRANSFER(BF16_AMX_STORE_BANK, storeUpper, storeLower)
	BF16_AMX_CLR
	RET

TEXT ·packResidentBF16AMXEightColumns(SB), NOSPLIT, $0-24
	MOVD packed+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD k+16(FP), R2
resident_bf16_amx_pack:
	VLD1.P 16(R1), [V16.H8]
	WORD $0x2E613A11 // shll v17.4s, v16.4h, #16
	WORD $0x6E613A12 // shll2 v18.4s, v16.8h, #16
	VFCVTL V17.S2, V20.D2
	VFCVTL2 V17.S4, V21.D2
	VFCVTL V18.S2, V22.D2
	VFCVTL2 V18.S4, V23.D2
	VST1 [V20.D2, V21.D2, V22.D2, V23.D2], (R0)
	ADD $256, R0, R0
	SUBS $1, R2, R2
	BNE resident_bf16_amx_pack
	RET


// Both inputs advance by one packed 16-element row. Only four
// of the eight 8x8 banks are needed for the square Gram matrix.
TEXT ·Gram16F64(SB), NOSPLIT, $0-24
	MOVD panel+0(FP), R0
	MOVD output+8(FP), R2
	MOVD k+16(FP), R3
	ORR $0x4000000000000000, R0, R0
	MOVD $0, R10
	MOVD $0x00110000, R11
	MOVD $0x00400040, R14
	MOVD $0x00510040, R15
	BF16_AMX_SET
gramFeatures:
	WORD $0x00201020 // LDY pair from R0
	WORD $0x00201000 // LDX pair from R0
	WORD $0x0020114a
	WORD $0x0020114b
	WORD $0x0020114e
	WORD $0x0020114f
	ADD $128, R0
	SUBS $1, R3
	BNE gramFeatures
	MOVD $0x0100000000000000, R19
	MOVD $0x0600000000000000, R20
	MOVD $0, R7
	MOVD $8, R6
gramUpper:
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	ADD R20, R7
	SUBS $1, R6
	BNE gramUpper
	MOVD $0x0400000000000000, R7
	MOVD $8, R6
gramLower:
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	ADD R20, R7
	SUBS $1, R6
	BNE gramLower
	BF16_AMX_CLR
	RET

// Read 32 consecutive columns from each row of a wider matrix.
TEXT ·TileF64Strided(SB), NOSPLIT, $0-40
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD stride+32(FP), R4
	LSL $3, R4, R5
	BF16_AMX_SETUP
	BF16_AMX_SET
	BF16_AMX_PRODUCTS($128, R5)
	BF16_AMX_TRANSFER(BF16_AMX_STORE_BANK, storeUpper, storeLower)
	BF16_AMX_CLR
	RET

// Both inputs are drawn from the same 32-wide Gram panel layout.
TEXT ·GramPanelF64(SB), NOSPLIT, $0-40
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD stride+32(FP), R4
	BF16_AMX_SETUP
	BF16_AMX_SET
	BF16_AMX_PRODUCTS($256, $256)
	BF16_AMX_TRANSFER(BF16_AMX_STORE_BANK, storeUpper, storeLower)
	BF16_AMX_CLR
	RET
