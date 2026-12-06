#include "textflag.h"

// Transpose four weight rows into four columns of features using V12–V15.
#define TRANSPOSE_BF16_4X4(a, b, c, d, f0, f1, f2, f3) \
    VZIP1 b.H4, a.H4, V12.H4; \
    VZIP2 b.H4, a.H4, V13.H4; \
    VZIP1 d.H4, c.H4, V14.H4; \
    VZIP2 d.H4, c.H4, V15.H4; \
    VZIP1 V14.S2, V12.S2, f0.S2; \
    VZIP2 V14.S2, V12.S2, f1.S2; \
    VZIP1 V15.S2, V13.S2, f2.S2; \
    VZIP2 V15.S2, V13.S2, f3.S2

// One D2 accumulator per pair of output columns keeps feature order intact.
// The by-element FMLA and SHLL #16 encodings below lack Go assembler forms.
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
	// Load four BF16 features from each of eight weight rows.
	VLD1.P 8(R1), [V4.H4]
	VLD1.P 8(R5), [V5.H4]
	VLD1.P 8(R6), [V6.H4]
	VLD1.P 8(R7), [V7.H4]
	VLD1.P 8(R8), [V8.H4]
	VLD1.P 8(R9), [V9.H4]
	VLD1.P 8(R10), [V10.H4]
	VLD1.P 8(R11), [V11.H4]
	TRANSPOSE_BF16_4X4(V4, V5, V6, V7, V16, V17, V18, V19)
	TRANSPOSE_BF16_4X4(V8, V9, V10, V11, V20, V21, V22, V23)
	VLD1.P 16(R0), [V12.S4]
	VFCVTL V12.S2, V30.D2
	VFCVTL2 V12.S4, V31.D2
	WORD $0x2E613A18 // shll v24.4s, v16.4h, #16
	WORD $0x2E613A99 // shll v25.4s, v20.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDE1340 // fmla v0.2d, v26.2d, v30.d[0]
	WORD $0x4FDE1361 // fmla v1.2d, v27.2d, v30.d[0]
	WORD $0x4FDE1382 // fmla v2.2d, v28.2d, v30.d[0]
	WORD $0x4FDE13A3 // fmla v3.2d, v29.2d, v30.d[0]
	WORD $0x2E613A38 // shll v24.4s, v17.4h, #16
	WORD $0x2E613AB9 // shll v25.4s, v21.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDE1B40 // fmla v0.2d, v26.2d, v30.d[1]
	WORD $0x4FDE1B61 // fmla v1.2d, v27.2d, v30.d[1]
	WORD $0x4FDE1B82 // fmla v2.2d, v28.2d, v30.d[1]
	WORD $0x4FDE1BA3 // fmla v3.2d, v29.2d, v30.d[1]
	WORD $0x2E613A58 // shll v24.4s, v18.4h, #16
	WORD $0x2E613AD9 // shll v25.4s, v22.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDF1340 // fmla v0.2d, v26.2d, v31.d[0]
	WORD $0x4FDF1361 // fmla v1.2d, v27.2d, v31.d[0]
	WORD $0x4FDF1382 // fmla v2.2d, v28.2d, v31.d[0]
	WORD $0x4FDF13A3 // fmla v3.2d, v29.2d, v31.d[0]
	WORD $0x2E613A78 // shll v24.4s, v19.4h, #16
	WORD $0x2E613AF9 // shll v25.4s, v23.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDF1B40 // fmla v0.2d, v26.2d, v31.d[1]
	WORD $0x4FDF1B61 // fmla v1.2d, v27.2d, v31.d[1]
	WORD $0x4FDF1B82 // fmla v2.2d, v28.2d, v31.d[1]
	WORD $0x4FDF1BA3 // fmla v3.2d, v29.2d, v31.d[1]
	SUBS $1, R3, R3
	BNE direct_bf16_features
	VFCVTN V0.D2, V20.S2
	VFCVTN2 V1.D2, V20.S4
	VFCVTN V2.D2, V21.S2
	VFCVTN2 V3.D2, V21.S4
	VST1 [V20.S4, V21.S4], (R2)
	RET

TEXT ·directBF16F64Tile2x8(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD ldc+32(FP), R20
	LSL $2, R20, R20
	LSL $2, R3, R21
	ADD R0, R21, R21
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
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
direct_bf16_pair_features:
	// Transpose four weight rows at a time, then widen their features once for both inputs.
	VLD1.P 8(R1), [V8.H4]
	VLD1.P 8(R5), [V9.H4]
	VLD1.P 8(R6), [V10.H4]
	VLD1.P 8(R7), [V11.H4]
	TRANSPOSE_BF16_4X4(V8, V9, V10, V11, V16, V17, V18, V19)
	VLD1.P 8(R8), [V8.H4]
	VLD1.P 8(R9), [V9.H4]
	VLD1.P 8(R10), [V10.H4]
	VLD1.P 8(R11), [V11.H4]
	TRANSPOSE_BF16_4X4(V8, V9, V10, V11, V20, V21, V22, V23)
	VLD1.P 16(R0), [V12.S4]
	VFCVTL V12.S2, V30.D2
	VFCVTL2 V12.S4, V31.D2
	VLD1.P 16(R21), [V13.S4]
	VFCVTL V13.S2, V14.D2
	VFCVTL2 V13.S4, V15.D2
	WORD $0x2E613A18 // shll v24.4s, v16.4h, #16
	WORD $0x2E613A99 // shll v25.4s, v20.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDE1340 // fmla v0.2d, v26.2d, v30.d[0]
	WORD $0x4FDE1361 // fmla v1.2d, v27.2d, v30.d[0]
	WORD $0x4FDE1382 // fmla v2.2d, v28.2d, v30.d[0]
	WORD $0x4FDE13A3 // fmla v3.2d, v29.2d, v30.d[0]
	WORD $0x4FCE1344 // fmla v4.2d, v26.2d, v14.d[0]
	WORD $0x4FCE1365 // fmla v5.2d, v27.2d, v14.d[0]
	WORD $0x4FCE1386 // fmla v6.2d, v28.2d, v14.d[0]
	WORD $0x4FCE13A7 // fmla v7.2d, v29.2d, v14.d[0]
	WORD $0x2E613A38 // shll v24.4s, v17.4h, #16
	WORD $0x2E613AB9 // shll v25.4s, v21.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDE1B40 // fmla v0.2d, v26.2d, v30.d[1]
	WORD $0x4FDE1B61 // fmla v1.2d, v27.2d, v30.d[1]
	WORD $0x4FDE1B82 // fmla v2.2d, v28.2d, v30.d[1]
	WORD $0x4FDE1BA3 // fmla v3.2d, v29.2d, v30.d[1]
	WORD $0x4FCE1B44 // fmla v4.2d, v26.2d, v14.d[1]
	WORD $0x4FCE1B65 // fmla v5.2d, v27.2d, v14.d[1]
	WORD $0x4FCE1B86 // fmla v6.2d, v28.2d, v14.d[1]
	WORD $0x4FCE1BA7 // fmla v7.2d, v29.2d, v14.d[1]
	WORD $0x2E613A58 // shll v24.4s, v18.4h, #16
	WORD $0x2E613AD9 // shll v25.4s, v22.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDF1340 // fmla v0.2d, v26.2d, v31.d[0]
	WORD $0x4FDF1361 // fmla v1.2d, v27.2d, v31.d[0]
	WORD $0x4FDF1382 // fmla v2.2d, v28.2d, v31.d[0]
	WORD $0x4FDF13A3 // fmla v3.2d, v29.2d, v31.d[0]
	WORD $0x4FCF1344 // fmla v4.2d, v26.2d, v15.d[0]
	WORD $0x4FCF1365 // fmla v5.2d, v27.2d, v15.d[0]
	WORD $0x4FCF1386 // fmla v6.2d, v28.2d, v15.d[0]
	WORD $0x4FCF13A7 // fmla v7.2d, v29.2d, v15.d[0]
	WORD $0x2E613A78 // shll v24.4s, v19.4h, #16
	WORD $0x2E613AF9 // shll v25.4s, v23.4h, #16
	VFCVTL V24.S2, V26.D2
	VFCVTL2 V24.S4, V27.D2
	VFCVTL V25.S2, V28.D2
	VFCVTL2 V25.S4, V29.D2
	WORD $0x4FDF1B40 // fmla v0.2d, v26.2d, v31.d[1]
	WORD $0x4FDF1B61 // fmla v1.2d, v27.2d, v31.d[1]
	WORD $0x4FDF1B82 // fmla v2.2d, v28.2d, v31.d[1]
	WORD $0x4FDF1BA3 // fmla v3.2d, v29.2d, v31.d[1]
	WORD $0x4FCF1B44 // fmla v4.2d, v26.2d, v15.d[1]
	WORD $0x4FCF1B65 // fmla v5.2d, v27.2d, v15.d[1]
	WORD $0x4FCF1B86 // fmla v6.2d, v28.2d, v15.d[1]
	WORD $0x4FCF1BA7 // fmla v7.2d, v29.2d, v15.d[1]
	SUBS $1, R3, R3
	BNE direct_bf16_pair_features
	VFCVTN V0.D2, V20.S2
	VFCVTN2 V1.D2, V20.S4
	VFCVTN V2.D2, V21.S2
	VFCVTN2 V3.D2, V21.S4
	VST1 [V20.S4, V21.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V4.D2, V20.S2
	VFCVTN2 V5.D2, V20.S4
	VFCVTN V6.D2, V21.S2
	VFCVTN2 V7.D2, V21.S4
	VST1 [V20.S4, V21.S4], (R2)
	RET

TEXT ·directBF16F64Tile4x4(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD ldc+32(FP), R20
	LSL $2, R20, R20
	LSL $1, R3, R4
	LSL $2, R3, R21
	LSR $2, R3, R3
	ADD R4, R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R21, R0, R12
	ADD R21, R12, R13
	ADD R21, R13, R14
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
direct_bf16_four_features:
	// Keep two accumulators per activation row while sharing the widened weights.
	VLD1.P 8(R1), [V8.H4]
	VLD1.P 8(R5), [V9.H4]
	VLD1.P 8(R6), [V10.H4]
	VLD1.P 8(R7), [V11.H4]
	TRANSPOSE_BF16_4X4(V8, V9, V10, V11, V16, V17, V18, V19)
	VLD1.P 16(R0), [V12.S4]
	VFCVTL V12.S2, V24.D2
	VFCVTL2 V12.S4, V25.D2
	VLD1.P 16(R12), [V12.S4]
	VFCVTL V12.S2, V26.D2
	VFCVTL2 V12.S4, V27.D2
	VLD1.P 16(R13), [V12.S4]
	VFCVTL V12.S2, V28.D2
	VFCVTL2 V12.S4, V29.D2
	VLD1.P 16(R14), [V12.S4]
	VFCVTL V12.S2, V30.D2
	VFCVTL2 V12.S4, V31.D2
	WORD $0x2E613A14 // shll v20.4s, v16.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	WORD $0x4FD812A0 // fmla v0.2d, v21.2d, v24.d[0]
	WORD $0x4FD812C1 // fmla v1.2d, v22.2d, v24.d[0]
	WORD $0x4FDA12A2 // fmla v2.2d, v21.2d, v26.d[0]
	WORD $0x4FDA12C3 // fmla v3.2d, v22.2d, v26.d[0]
	WORD $0x4FDC12A4 // fmla v4.2d, v21.2d, v28.d[0]
	WORD $0x4FDC12C5 // fmla v5.2d, v22.2d, v28.d[0]
	WORD $0x4FDE12A6 // fmla v6.2d, v21.2d, v30.d[0]
	WORD $0x4FDE12C7 // fmla v7.2d, v22.2d, v30.d[0]
	WORD $0x2E613A34 // shll v20.4s, v17.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	WORD $0x4FD81AA0 // fmla v0.2d, v21.2d, v24.d[1]
	WORD $0x4FD81AC1 // fmla v1.2d, v22.2d, v24.d[1]
	WORD $0x4FDA1AA2 // fmla v2.2d, v21.2d, v26.d[1]
	WORD $0x4FDA1AC3 // fmla v3.2d, v22.2d, v26.d[1]
	WORD $0x4FDC1AA4 // fmla v4.2d, v21.2d, v28.d[1]
	WORD $0x4FDC1AC5 // fmla v5.2d, v22.2d, v28.d[1]
	WORD $0x4FDE1AA6 // fmla v6.2d, v21.2d, v30.d[1]
	WORD $0x4FDE1AC7 // fmla v7.2d, v22.2d, v30.d[1]
	WORD $0x2E613A54 // shll v20.4s, v18.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	WORD $0x4FD912A0 // fmla v0.2d, v21.2d, v25.d[0]
	WORD $0x4FD912C1 // fmla v1.2d, v22.2d, v25.d[0]
	WORD $0x4FDB12A2 // fmla v2.2d, v21.2d, v27.d[0]
	WORD $0x4FDB12C3 // fmla v3.2d, v22.2d, v27.d[0]
	WORD $0x4FDD12A4 // fmla v4.2d, v21.2d, v29.d[0]
	WORD $0x4FDD12C5 // fmla v5.2d, v22.2d, v29.d[0]
	WORD $0x4FDF12A6 // fmla v6.2d, v21.2d, v31.d[0]
	WORD $0x4FDF12C7 // fmla v7.2d, v22.2d, v31.d[0]
	WORD $0x2E613A74 // shll v20.4s, v19.4h, #16
	VFCVTL V20.S2, V21.D2
	VFCVTL2 V20.S4, V22.D2
	WORD $0x4FD91AA0 // fmla v0.2d, v21.2d, v25.d[1]
	WORD $0x4FD91AC1 // fmla v1.2d, v22.2d, v25.d[1]
	WORD $0x4FDB1AA2 // fmla v2.2d, v21.2d, v27.d[1]
	WORD $0x4FDB1AC3 // fmla v3.2d, v22.2d, v27.d[1]
	WORD $0x4FDD1AA4 // fmla v4.2d, v21.2d, v29.d[1]
	WORD $0x4FDD1AC5 // fmla v5.2d, v22.2d, v29.d[1]
	WORD $0x4FDF1AA6 // fmla v6.2d, v21.2d, v31.d[1]
	WORD $0x4FDF1AC7 // fmla v7.2d, v22.2d, v31.d[1]
	SUBS $1, R3, R3
	BNE direct_bf16_four_features
	VFCVTN V0.D2, V20.S2
	VFCVTN2 V1.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V2.D2, V20.S2
	VFCVTN2 V3.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V4.D2, V20.S2
	VFCVTN2 V5.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V6.D2, V20.S2
	VFCVTN2 V7.D2, V20.S4
	VST1 [V20.S4], (R2)
	RET

TEXT ·directBF16F64Tile8x4(SB), NOSPLIT, $0-40
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD ldc+32(FP), R20
	LSL $2, R20, R20
	LSL $1, R3, R4
	LSL $2, R3, R21
	LSR $1, R3, R3
	ADD R4, R1, R5
	ADD R4, R5, R6
	ADD R4, R6, R7
	ADD R21, R0, R12
	ADD R21, R12, R13
	ADD R21, R13, R14
	ADD R21, R14, R15
	ADD R21, R15, R16
	ADD R21, R16, R17
	ADD R21, R17, R22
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
direct_bf16_eight_features:
	// Load and transpose two features from four weight rows.
	FMOVS.P 4(R1), F16
	FMOVS.P 4(R5), F17
	FMOVS.P 4(R6), F18
	FMOVS.P 4(R7), F19
	VZIP1 V17.H4, V16.H4, V24.H4
	VZIP1 V19.H4, V18.H4, V25.H4
	VZIP1 V25.S2, V24.S2, V28.S2
	VZIP2 V25.S2, V24.S2, V29.S2
	// Widen the two consecutive features for each activation row.
	VLD1.P 8(R0), [V24.S2]
	VFCVTL V24.S2, V16.D2
	VLD1.P 8(R12), [V24.S2]
	VFCVTL V24.S2, V17.D2
	VLD1.P 8(R13), [V24.S2]
	VFCVTL V24.S2, V18.D2
	VLD1.P 8(R14), [V24.S2]
	VFCVTL V24.S2, V19.D2
	VLD1.P 8(R15), [V24.S2]
	VFCVTL V24.S2, V20.D2
	VLD1.P 8(R16), [V24.S2]
	VFCVTL V24.S2, V21.D2
	VLD1.P 8(R17), [V24.S2]
	VFCVTL V24.S2, V22.D2
	VLD1.P 8(R22), [V24.S2]
	VFCVTL V24.S2, V23.D2
	WORD $0x2E613B98 // shll v24.4s, v28.4h, #16
	VFCVTL V24.S2, V25.D2
	VFCVTL2 V24.S4, V26.D2
	WORD $0x4FD01320 // fmla v0.2d, v25.2d, v16.d[0]
	WORD $0x4FD01341 // fmla v1.2d, v26.2d, v16.d[0]
	WORD $0x4FD11322 // fmla v2.2d, v25.2d, v17.d[0]
	WORD $0x4FD11343 // fmla v3.2d, v26.2d, v17.d[0]
	WORD $0x4FD21324 // fmla v4.2d, v25.2d, v18.d[0]
	WORD $0x4FD21345 // fmla v5.2d, v26.2d, v18.d[0]
	WORD $0x4FD31326 // fmla v6.2d, v25.2d, v19.d[0]
	WORD $0x4FD31347 // fmla v7.2d, v26.2d, v19.d[0]
	WORD $0x4FD41328 // fmla v8.2d, v25.2d, v20.d[0]
	WORD $0x4FD41349 // fmla v9.2d, v26.2d, v20.d[0]
	WORD $0x4FD5132A // fmla v10.2d, v25.2d, v21.d[0]
	WORD $0x4FD5134B // fmla v11.2d, v26.2d, v21.d[0]
	WORD $0x4FD6132C // fmla v12.2d, v25.2d, v22.d[0]
	WORD $0x4FD6134D // fmla v13.2d, v26.2d, v22.d[0]
	WORD $0x4FD7132E // fmla v14.2d, v25.2d, v23.d[0]
	WORD $0x4FD7134F // fmla v15.2d, v26.2d, v23.d[0]
	WORD $0x2E613BB8 // shll v24.4s, v29.4h, #16
	VFCVTL V24.S2, V25.D2
	VFCVTL2 V24.S4, V26.D2
	WORD $0x4FD01B20 // fmla v0.2d, v25.2d, v16.d[1]
	WORD $0x4FD01B41 // fmla v1.2d, v26.2d, v16.d[1]
	WORD $0x4FD11B22 // fmla v2.2d, v25.2d, v17.d[1]
	WORD $0x4FD11B43 // fmla v3.2d, v26.2d, v17.d[1]
	WORD $0x4FD21B24 // fmla v4.2d, v25.2d, v18.d[1]
	WORD $0x4FD21B45 // fmla v5.2d, v26.2d, v18.d[1]
	WORD $0x4FD31B26 // fmla v6.2d, v25.2d, v19.d[1]
	WORD $0x4FD31B47 // fmla v7.2d, v26.2d, v19.d[1]
	WORD $0x4FD41B28 // fmla v8.2d, v25.2d, v20.d[1]
	WORD $0x4FD41B49 // fmla v9.2d, v26.2d, v20.d[1]
	WORD $0x4FD51B2A // fmla v10.2d, v25.2d, v21.d[1]
	WORD $0x4FD51B4B // fmla v11.2d, v26.2d, v21.d[1]
	WORD $0x4FD61B2C // fmla v12.2d, v25.2d, v22.d[1]
	WORD $0x4FD61B4D // fmla v13.2d, v26.2d, v22.d[1]
	WORD $0x4FD71B2E // fmla v14.2d, v25.2d, v23.d[1]
	WORD $0x4FD71B4F // fmla v15.2d, v26.2d, v23.d[1]
	SUBS $1, R3, R3
	BNE direct_bf16_eight_features
	VFCVTN V0.D2, V20.S2
	VFCVTN2 V1.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V2.D2, V20.S2
	VFCVTN2 V3.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V4.D2, V20.S2
	VFCVTN2 V5.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V6.D2, V20.S2
	VFCVTN2 V7.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V8.D2, V20.S2
	VFCVTN2 V9.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V10.D2, V20.S2
	VFCVTN2 V11.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V12.D2, V20.S2
	VFCVTN2 V13.D2, V20.S4
	VST1 [V20.S4], (R2)
	ADD R20, R2, R2
	VFCVTN V14.D2, V20.S2
	VFCVTN2 V15.D2, V20.S4
	VST1 [V20.S4], (R2)
	RET
