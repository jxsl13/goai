//go:build bf16resident

#include "textflag.h"

TEXT ·checkpointBF16F64Tile1x8(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
loop_checkpointBF16F64Tile1x8:
	VLD1.P 16(R1), [V16.H8]
	WORD $0x2E613A11 // shll v17.4s, v16.4h, #16
	WORD $0x6E613A12 // shll2 v18.4s, v16.8h, #16
	WORD $0x0E617A34 // fcvtl v20.2d, v17.2s
	WORD $0x4E617A35 // fcvtl2 v21.2d, v17.4s
	WORD $0x0E617A56 // fcvtl v22.2d, v18.2s
	WORD $0x4E617A57 // fcvtl2 v23.2d, v18.4s
	FMOVS.P 4(R0), F24
	FCVTSD F24, F24
	WORD $0x4FD81280 // fmla v0.2d, v20.2d, v24.d[0]
	WORD $0x4FD812A1 // fmla v1.2d, v21.2d, v24.d[0]
	WORD $0x4FD812C2 // fmla v2.2d, v22.2d, v24.d[0]
	WORD $0x4FD812E3 // fmla v3.2d, v23.2d, v24.d[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16F64Tile1x8
	WORD $0x0E616814 // fcvtn v20.2s, v0.2d
	WORD $0x4E616834 // fcvtn2 v20.4s, v1.2d
	WORD $0x0E616855 // fcvtn v21.2s, v2.2d
	WORD $0x4E616875 // fcvtn2 v21.4s, v3.2d
	VST1 [V20.S4, V21.S4], (R2)
	RET

TEXT ·checkpointBF16F64Tile2x8(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	LSL $2, R4, R4
	MOVD ldc+40(FP), R5
	LSL $2, R5, R5
	ADD R4, R0, R6
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
loop_checkpointBF16F64Tile2x8:
	VLD1.P 16(R1), [V16.H8]
	WORD $0x2E613A11 // shll v17.4s, v16.4h, #16
	WORD $0x6E613A12 // shll2 v18.4s, v16.8h, #16
	WORD $0x0E617A34 // fcvtl v20.2d, v17.2s
	WORD $0x4E617A35 // fcvtl2 v21.2d, v17.4s
	WORD $0x0E617A56 // fcvtl v22.2d, v18.2s
	WORD $0x4E617A57 // fcvtl2 v23.2d, v18.4s
	FMOVS.P 4(R0), F24
	FCVTSD F24, F24
	WORD $0x4FD81280 // fmla v0.2d, v20.2d, v24.d[0]
	WORD $0x4FD812A1 // fmla v1.2d, v21.2d, v24.d[0]
	WORD $0x4FD812C2 // fmla v2.2d, v22.2d, v24.d[0]
	WORD $0x4FD812E3 // fmla v3.2d, v23.2d, v24.d[0]
	FMOVS.P 4(R6), F25
	FCVTSD F25, F25
	WORD $0x4FD91284 // fmla v4.2d, v20.2d, v25.d[0]
	WORD $0x4FD912A5 // fmla v5.2d, v21.2d, v25.d[0]
	WORD $0x4FD912C6 // fmla v6.2d, v22.2d, v25.d[0]
	WORD $0x4FD912E7 // fmla v7.2d, v23.2d, v25.d[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16F64Tile2x8
	WORD $0x0E616814 // fcvtn v20.2s, v0.2d
	WORD $0x4E616834 // fcvtn2 v20.4s, v1.2d
	WORD $0x0E616855 // fcvtn v21.2s, v2.2d
	WORD $0x4E616875 // fcvtn2 v21.4s, v3.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616894 // fcvtn v20.2s, v4.2d
	WORD $0x4E6168B4 // fcvtn2 v20.4s, v5.2d
	WORD $0x0E6168D5 // fcvtn v21.2s, v6.2d
	WORD $0x4E6168F5 // fcvtn2 v21.4s, v7.2d
	VST1 [V20.S4, V21.S4], (R2)
	RET

TEXT ·checkpointBF16F64Tile4x8(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	LSL $2, R4, R4
	MOVD ldc+40(FP), R5
	LSL $2, R5, R5
	ADD R4, R0, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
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
loop_checkpointBF16F64Tile4x8:
	VLD1.P 16(R1), [V16.H8]
	WORD $0x2E613A11 // shll v17.4s, v16.4h, #16
	WORD $0x6E613A12 // shll2 v18.4s, v16.8h, #16
	WORD $0x0E617A34 // fcvtl v20.2d, v17.2s
	WORD $0x4E617A35 // fcvtl2 v21.2d, v17.4s
	WORD $0x0E617A56 // fcvtl v22.2d, v18.2s
	WORD $0x4E617A57 // fcvtl2 v23.2d, v18.4s
	FMOVS.P 4(R0), F24
	FCVTSD F24, F24
	WORD $0x4FD81280 // fmla v0.2d, v20.2d, v24.d[0]
	WORD $0x4FD812A1 // fmla v1.2d, v21.2d, v24.d[0]
	WORD $0x4FD812C2 // fmla v2.2d, v22.2d, v24.d[0]
	WORD $0x4FD812E3 // fmla v3.2d, v23.2d, v24.d[0]
	FMOVS.P 4(R6), F25
	FCVTSD F25, F25
	WORD $0x4FD91284 // fmla v4.2d, v20.2d, v25.d[0]
	WORD $0x4FD912A5 // fmla v5.2d, v21.2d, v25.d[0]
	WORD $0x4FD912C6 // fmla v6.2d, v22.2d, v25.d[0]
	WORD $0x4FD912E7 // fmla v7.2d, v23.2d, v25.d[0]
	FMOVS.P 4(R7), F26
	FCVTSD F26, F26
	WORD $0x4FDA1288 // fmla v8.2d, v20.2d, v26.d[0]
	WORD $0x4FDA12A9 // fmla v9.2d, v21.2d, v26.d[0]
	WORD $0x4FDA12CA // fmla v10.2d, v22.2d, v26.d[0]
	WORD $0x4FDA12EB // fmla v11.2d, v23.2d, v26.d[0]
	FMOVS.P 4(R8), F27
	FCVTSD F27, F27
	WORD $0x4FDB128C // fmla v12.2d, v20.2d, v27.d[0]
	WORD $0x4FDB12AD // fmla v13.2d, v21.2d, v27.d[0]
	WORD $0x4FDB12CE // fmla v14.2d, v22.2d, v27.d[0]
	WORD $0x4FDB12EF // fmla v15.2d, v23.2d, v27.d[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16F64Tile4x8
	WORD $0x0E616814 // fcvtn v20.2s, v0.2d
	WORD $0x4E616834 // fcvtn2 v20.4s, v1.2d
	WORD $0x0E616855 // fcvtn v21.2s, v2.2d
	WORD $0x4E616875 // fcvtn2 v21.4s, v3.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616894 // fcvtn v20.2s, v4.2d
	WORD $0x4E6168B4 // fcvtn2 v20.4s, v5.2d
	WORD $0x0E6168D5 // fcvtn v21.2s, v6.2d
	WORD $0x4E6168F5 // fcvtn2 v21.4s, v7.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616914 // fcvtn v20.2s, v8.2d
	WORD $0x4E616934 // fcvtn2 v20.4s, v9.2d
	WORD $0x0E616955 // fcvtn v21.2s, v10.2d
	WORD $0x4E616975 // fcvtn2 v21.4s, v11.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616994 // fcvtn v20.2s, v12.2d
	WORD $0x4E6169B4 // fcvtn2 v20.4s, v13.2d
	WORD $0x0E6169D5 // fcvtn v21.2s, v14.2d
	WORD $0x4E6169F5 // fcvtn2 v21.4s, v15.2d
	VST1 [V20.S4, V21.S4], (R2)
	RET

TEXT ·checkpointBF16F64WideTile4x8(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	LSL $3, R4, R4
	MOVD ldc+40(FP), R5
	LSL $2, R5, R5
	ADD R4, R0, R6
	ADD R4, R6, R7
	ADD R4, R7, R8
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
loop_checkpointBF16F64WideTile4x8:
	VLD1.P 16(R1), [V16.H8]
	WORD $0x2E613A11 // shll v17.4s, v16.4h, #16
	WORD $0x6E613A12 // shll2 v18.4s, v16.8h, #16
	WORD $0x0E617A34 // fcvtl v20.2d, v17.2s
	WORD $0x4E617A35 // fcvtl2 v21.2d, v17.4s
	WORD $0x0E617A56 // fcvtl v22.2d, v18.2s
	WORD $0x4E617A57 // fcvtl2 v23.2d, v18.4s
	FMOVD.P 8(R0), F24
	WORD $0x4FD81280 // fmla v0.2d, v20.2d, v24.d[0]
	WORD $0x4FD812A1 // fmla v1.2d, v21.2d, v24.d[0]
	WORD $0x4FD812C2 // fmla v2.2d, v22.2d, v24.d[0]
	WORD $0x4FD812E3 // fmla v3.2d, v23.2d, v24.d[0]
	FMOVD.P 8(R6), F25
	WORD $0x4FD91284 // fmla v4.2d, v20.2d, v25.d[0]
	WORD $0x4FD912A5 // fmla v5.2d, v21.2d, v25.d[0]
	WORD $0x4FD912C6 // fmla v6.2d, v22.2d, v25.d[0]
	WORD $0x4FD912E7 // fmla v7.2d, v23.2d, v25.d[0]
	FMOVD.P 8(R7), F26
	WORD $0x4FDA1288 // fmla v8.2d, v20.2d, v26.d[0]
	WORD $0x4FDA12A9 // fmla v9.2d, v21.2d, v26.d[0]
	WORD $0x4FDA12CA // fmla v10.2d, v22.2d, v26.d[0]
	WORD $0x4FDA12EB // fmla v11.2d, v23.2d, v26.d[0]
	FMOVD.P 8(R8), F27
	WORD $0x4FDB128C // fmla v12.2d, v20.2d, v27.d[0]
	WORD $0x4FDB12AD // fmla v13.2d, v21.2d, v27.d[0]
	WORD $0x4FDB12CE // fmla v14.2d, v22.2d, v27.d[0]
	WORD $0x4FDB12EF // fmla v15.2d, v23.2d, v27.d[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16F64WideTile4x8
	WORD $0x0E616814 // fcvtn v20.2s, v0.2d
	WORD $0x4E616834 // fcvtn2 v20.4s, v1.2d
	WORD $0x0E616855 // fcvtn v21.2s, v2.2d
	WORD $0x4E616875 // fcvtn2 v21.4s, v3.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616894 // fcvtn v20.2s, v4.2d
	WORD $0x4E6168B4 // fcvtn2 v20.4s, v5.2d
	WORD $0x0E6168D5 // fcvtn v21.2s, v6.2d
	WORD $0x4E6168F5 // fcvtn2 v21.4s, v7.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616914 // fcvtn v20.2s, v8.2d
	WORD $0x4E616934 // fcvtn2 v20.4s, v9.2d
	WORD $0x0E616955 // fcvtn v21.2s, v10.2d
	WORD $0x4E616975 // fcvtn2 v21.4s, v11.2d
	VST1 [V20.S4, V21.S4], (R2)
	ADD R5, R2, R2
	WORD $0x0E616994 // fcvtn v20.2s, v12.2d
	WORD $0x4E6169B4 // fcvtn2 v20.4s, v13.2d
	WORD $0x0E6169D5 // fcvtn v21.2s, v14.2d
	WORD $0x4E6169F5 // fcvtn2 v21.4s, v15.2d
	VST1 [V20.S4, V21.S4], (R2)
	RET
