#include "textflag.h"

// Eight activation rows and four dequantized columns, packed by feature.
TEXT ·packedQuantF64Tile8x4(SB), NOSPLIT, $0-40
	MOVD input+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	MOVD ldc+32(FP), R4
	LSL $2, R4, R4
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
	VMOVI $0, V8.B16
	VMOVI $0, V9.B16
	VMOVI $0, V10.B16
	VMOVI $0, V11.B16
	VMOVI $0, V12.B16
	VMOVI $0, V13.B16
	VMOVI $0, V14.B16
	VMOVI $0, V15.B16
quant_neon_features:
	VLD1.P 64(R0), [V16.D2, V17.D2, V18.D2, V19.D2]
	VLD1.P 32(R1), [V20.D2, V21.D2]
	WORD $0x4fd01280 // fmla v0.2d, v20.2d, v16.d[0]
	WORD $0x4fd012a1 // fmla v1.2d, v21.2d, v16.d[0]
	WORD $0x4fd01a82 // fmla v2.2d, v20.2d, v16.d[1]
	WORD $0x4fd01aa3 // fmla v3.2d, v21.2d, v16.d[1]
	WORD $0x4fd11284 // fmla v4.2d, v20.2d, v17.d[0]
	WORD $0x4fd112a5 // fmla v5.2d, v21.2d, v17.d[0]
	WORD $0x4fd11a86 // fmla v6.2d, v20.2d, v17.d[1]
	WORD $0x4fd11aa7 // fmla v7.2d, v21.2d, v17.d[1]
	WORD $0x4fd21288 // fmla v8.2d, v20.2d, v18.d[0]
	WORD $0x4fd212a9 // fmla v9.2d, v21.2d, v18.d[0]
	WORD $0x4fd21a8a // fmla v10.2d, v20.2d, v18.d[1]
	WORD $0x4fd21aab // fmla v11.2d, v21.2d, v18.d[1]
	WORD $0x4fd3128c // fmla v12.2d, v20.2d, v19.d[0]
	WORD $0x4fd312ad // fmla v13.2d, v21.2d, v19.d[0]
	WORD $0x4fd31a8e // fmla v14.2d, v20.2d, v19.d[1]
	WORD $0x4fd31aaf // fmla v15.2d, v21.2d, v19.d[1]
	SUBS $1, R3, R3
	BNE quant_neon_features
	VFCVTN V0.D2, V20.S2
	VFCVTN2 V1.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V2.D2, V20.S2
	VFCVTN2 V3.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V4.D2, V20.S2
	VFCVTN2 V5.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V6.D2, V20.S2
	VFCVTN2 V7.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V8.D2, V20.S2
	VFCVTN2 V9.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V10.D2, V20.S2
	VFCVTN2 V11.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V12.D2, V20.S2
	VFCVTN2 V13.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R4, R2, R2
	VFCVTN V14.D2, V20.S2
	VFCVTN2 V15.D2, V20.S4
	VST1 [V20.S4], (R2)
	RET
