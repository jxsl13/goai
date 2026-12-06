#include "textflag.h"

TEXT ·directBF16F64Tile1x8(SB), NOSPLIT, $0-32
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	LSL $1, R3, R4
	LSR $2, R3, R3
	ADD R4, R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
	ADD R4, R8, R9
	ADD R4, R9, R10
	ADD R4, R10, R11
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
direct_bf16_features:
	VLD1.P 8(R1), [V4.H4]
	VLD1.P 8(R5), [V5.H4]
	VLD1.P 8(R6), [V6.H4]
	VLD1.P 8(R7), [V7.H4]
	VLD1.P 8(R8), [V8.H4]
	VLD1.P 8(R9), [V9.H4]
	VLD1.P 8(R10), [V10.H4]
	VLD1.P 8(R11), [V11.H4]
	VZIP1 V5.H4, V4.H4, V12.H4
	VZIP2 V5.H4, V4.H4, V13.H4
	VZIP1 V7.H4, V6.H4, V14.H4
	VZIP2 V7.H4, V6.H4, V15.H4
	VZIP1 V14.S2, V12.S2, V16.S2
	VZIP2 V14.S2, V12.S2, V17.S2
	VZIP1 V15.S2, V13.S2, V18.S2
	VZIP2 V15.S2, V13.S2, V19.S2
	VZIP1 V9.H4, V8.H4, V12.H4
	VZIP2 V9.H4, V8.H4, V13.H4
	VZIP1 V11.H4, V10.H4, V14.H4
	VZIP2 V11.H4, V10.H4, V15.H4
	VZIP1 V14.S2, V12.S2, V20.S2
	VZIP2 V14.S2, V12.S2, V21.S2
	VZIP1 V15.S2, V13.S2, V22.S2
	VZIP2 V15.S2, V13.S2, V23.S2
	VLD1.P 16(R0), [V12.S4]
	WORD $0x0E61799E // fcvtl v30.2d, v12.2s
	WORD $0x4E61799F // fcvtl2 v31.2d, v12.4s
	WORD $0x2E613A18 // shll v24.4s, v16.4h, #16
	WORD $0x2E613A99 // shll v25.4s, v20.4h, #16
	WORD $0x0E617B1A // fcvtl v26.2d, v24.2s
	WORD $0x4E617B1B // fcvtl2 v27.2d, v24.4s
	WORD $0x0E617B3C // fcvtl v28.2d, v25.2s
	WORD $0x4E617B3D // fcvtl2 v29.2d, v25.4s
	WORD $0x4FDE1340 // fmla v0.2d, v26.2d, v30.d[0]
	WORD $0x4FDE1361 // fmla v1.2d, v27.2d, v30.d[0]
	WORD $0x4FDE1382 // fmla v2.2d, v28.2d, v30.d[0]
	WORD $0x4FDE13A3 // fmla v3.2d, v29.2d, v30.d[0]
	WORD $0x2E613A38 // shll v24.4s, v17.4h, #16
	WORD $0x2E613AB9 // shll v25.4s, v21.4h, #16
	WORD $0x0E617B1A // fcvtl v26.2d, v24.2s
	WORD $0x4E617B1B // fcvtl2 v27.2d, v24.4s
	WORD $0x0E617B3C // fcvtl v28.2d, v25.2s
	WORD $0x4E617B3D // fcvtl2 v29.2d, v25.4s
	WORD $0x4FDE1B40 // fmla v0.2d, v26.2d, v30.d[1]
	WORD $0x4FDE1B61 // fmla v1.2d, v27.2d, v30.d[1]
	WORD $0x4FDE1B82 // fmla v2.2d, v28.2d, v30.d[1]
	WORD $0x4FDE1BA3 // fmla v3.2d, v29.2d, v30.d[1]
	WORD $0x2E613A58 // shll v24.4s, v18.4h, #16
	WORD $0x2E613AD9 // shll v25.4s, v22.4h, #16
	WORD $0x0E617B1A // fcvtl v26.2d, v24.2s
	WORD $0x4E617B1B // fcvtl2 v27.2d, v24.4s
	WORD $0x0E617B3C // fcvtl v28.2d, v25.2s
	WORD $0x4E617B3D // fcvtl2 v29.2d, v25.4s
	WORD $0x4FDF1340 // fmla v0.2d, v26.2d, v31.d[0]
	WORD $0x4FDF1361 // fmla v1.2d, v27.2d, v31.d[0]
	WORD $0x4FDF1382 // fmla v2.2d, v28.2d, v31.d[0]
	WORD $0x4FDF13A3 // fmla v3.2d, v29.2d, v31.d[0]
	WORD $0x2E613A78 // shll v24.4s, v19.4h, #16
	WORD $0x2E613AF9 // shll v25.4s, v23.4h, #16
	WORD $0x0E617B1A // fcvtl v26.2d, v24.2s
	WORD $0x4E617B1B // fcvtl2 v27.2d, v24.4s
	WORD $0x0E617B3C // fcvtl v28.2d, v25.2s
	WORD $0x4E617B3D // fcvtl2 v29.2d, v25.4s
	WORD $0x4FDF1B40 // fmla v0.2d, v26.2d, v31.d[1]
	WORD $0x4FDF1B61 // fmla v1.2d, v27.2d, v31.d[1]
	WORD $0x4FDF1B82 // fmla v2.2d, v28.2d, v31.d[1]
	WORD $0x4FDF1BA3 // fmla v3.2d, v29.2d, v31.d[1]
	SUBS $1, R3, R3
	BNE direct_bf16_features
	WORD $0x0E616814 // fcvtn v20.2s, v0.2d
	WORD $0x4E616834 // fcvtn2 v20.4s, v1.2d
	WORD $0x0E616855 // fcvtn v21.2s, v2.2d
	WORD $0x4E616875 // fcvtn2 v21.4s, v3.2d
	VST1 [V20.S4, V21.S4], (R2)
	RET
