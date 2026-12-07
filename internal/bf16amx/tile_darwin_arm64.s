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
#define BF16_AMX_STORE_BANK ORR R7, R2, R8; WORD $0x002010A8; ADD R19, R7, R7; ADD $64, R2, R2

// X has four packed eight-column vectors and Y has two eight-row vectors.
// Eight independent F64 banks cover the full output tile. Each bank receives
// products in ascending feature order, with no scheduler call inside the frame.
TEXT ·TileF64(SB), NOSPLIT, $0-40
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD stride+32(FP), R4
	LSL $3, R4, R4
	SUB $256, R4, R4
	ORR $0x4000000000000000, R0, R0
	ORR $0x5000000000000000, R1, R1
	MOVD $0x00000000, R10
	MOVD $0x00110000, R11
	MOVD $0x00220000, R12
	MOVD $0x00330000, R13
	MOVD $0x00400040, R14
	MOVD $0x00510040, R15
	MOVD $0x00620040, R16
	MOVD $0x00730040, R17
	BF16_AMX_SET
bf16_amx_features:
	WORD $0x00201020 // ldy pair, Y0–Y1 from R0
	WORD $0x00201001 // ldx quad, X0–X3 from R1
	WORD $0x0020114a // fma64 bank 0
	WORD $0x0020114b // fma64 bank 1
	WORD $0x0020114c // fma64 bank 2
	WORD $0x0020114d // fma64 bank 3
	WORD $0x0020114e // fma64 bank 4
	WORD $0x0020114f // fma64 bank 5
	WORD $0x00201150 // fma64 bank 6
	WORD $0x00201151 // fma64 bank 7
	ADD $128, R0, R0
	ADD $256, R1, R1
	SUBS $1, R3, R3
	BNE bf16_amx_features
	MOVD $0x0100000000000000, R19
	MOVD $0x0400000000000000, R20
	MOVD $0, R7
	MOVD $8, R6
bf16_amx_store_upper:
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	ADD R20, R7, R7
	ADD R4, R2, R2
	SUBS $1, R6, R6
	BNE bf16_amx_store_upper
	MOVD R20, R7
	MOVD $8, R6
bf16_amx_store_lower:
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	BF16_AMX_STORE_BANK
	ADD R20, R7, R7
	ADD R4, R2, R2
	SUBS $1, R6, R6
	BNE bf16_amx_store_lower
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

