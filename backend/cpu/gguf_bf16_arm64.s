//go:build goexperiment.simd && !bf16resident

#include "textflag.h"

TEXT ·checkpointBF16Tile2x16(SB), NOSPLIT, $0-56
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	MOVD ldc+40(FP), R5
	MOVD rows+48(FP), R6
	LSL $2, R4, R4
	LSL $2, R5, R5
	MOVD R0, R7
	CMP $1, R6
	BEQ loopsetup_checkpointBF16Tile2x16
	ADD R4, R0, R7
loopsetup_checkpointBF16Tile2x16:
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
loop_checkpointBF16Tile2x16:
	VLD1.P 32(R1), [V8.H8, V9.H8]
	WORD $0x2E613910 // shll v16.4s, v8.4h, #16
	WORD $0x6E613911 // shll2 v17.4s, v8.8h, #16
	WORD $0x2E613932 // shll v18.4s, v9.4h, #16
	WORD $0x6E613933 // shll2 v19.4s, v9.8h, #16
	FMOVS.P 4(R0), F26
	FMOVS.P 4(R7), F27
	WORD $0x4F9A1200 // fmla v0.4s, v16.4s, v26.s[0]
	WORD $0x4F9A1221 // fmla v1.4s, v17.4s, v26.s[0]
	WORD $0x4F9A1242 // fmla v2.4s, v18.4s, v26.s[0]
	WORD $0x4F9A1263 // fmla v3.4s, v19.4s, v26.s[0]
	WORD $0x4F9B1204 // fmla v4.4s, v16.4s, v27.s[0]
	WORD $0x4F9B1225 // fmla v5.4s, v17.4s, v27.s[0]
	WORD $0x4F9B1246 // fmla v6.4s, v18.4s, v27.s[0]
	WORD $0x4F9B1267 // fmla v7.4s, v19.4s, v27.s[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16Tile2x16
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R2)
	CMP $1, R6
	BEQ done_checkpointBF16Tile2x16
	ADD R5, R2, R2
	VST1 [V4.S4, V5.S4, V6.S4, V7.S4], (R2)
done_checkpointBF16Tile2x16:
	RET

TEXT ·checkpointBF16Tile4x16(SB), NOSPLIT, $0-48
	MOVD x+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD dst+16(FP), R2
	MOVD k+24(FP), R3
	MOVD lda+32(FP), R4
	MOVD ldc+40(FP), R5
	LSL $2, R4, R4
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
loop_checkpointBF16Tile4x16:
	VLD1.P 32(R1), [V20.H8, V21.H8]
	WORD $0x2E613A90 // shll v16.4s, v20.4h, #16
	WORD $0x6E613A91 // shll2 v17.4s, v20.8h, #16
	WORD $0x2E613AB2 // shll v18.4s, v21.4h, #16
	WORD $0x6E613AB3 // shll2 v19.4s, v21.8h, #16
	FMOVS.P 4(R0), F26
	FMOVS.P 4(R6), F27
	FMOVS.P 4(R7), F28
	FMOVS.P 4(R8), F29
	WORD $0x4F9A1200 // fmla v0.4s, v16.4s, v26.s[0]
	WORD $0x4F9A1221 // fmla v1.4s, v17.4s, v26.s[0]
	WORD $0x4F9A1242 // fmla v2.4s, v18.4s, v26.s[0]
	WORD $0x4F9A1263 // fmla v3.4s, v19.4s, v26.s[0]
	WORD $0x4F9B1204 // fmla v4.4s, v16.4s, v27.s[0]
	WORD $0x4F9B1225 // fmla v5.4s, v17.4s, v27.s[0]
	WORD $0x4F9B1246 // fmla v6.4s, v18.4s, v27.s[0]
	WORD $0x4F9B1267 // fmla v7.4s, v19.4s, v27.s[0]
	WORD $0x4F9C1208 // fmla v8.4s, v16.4s, v28.s[0]
	WORD $0x4F9C1229 // fmla v9.4s, v17.4s, v28.s[0]
	WORD $0x4F9C124A // fmla v10.4s, v18.4s, v28.s[0]
	WORD $0x4F9C126B // fmla v11.4s, v19.4s, v28.s[0]
	WORD $0x4F9D120C // fmla v12.4s, v16.4s, v29.s[0]
	WORD $0x4F9D122D // fmla v13.4s, v17.4s, v29.s[0]
	WORD $0x4F9D124E // fmla v14.4s, v18.4s, v29.s[0]
	WORD $0x4F9D126F // fmla v15.4s, v19.4s, v29.s[0]
	SUBS $1, R3, R3
	BNE loop_checkpointBF16Tile4x16
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R2)
	ADD R5, R2, R2
	VST1 [V4.S4, V5.S4, V6.S4, V7.S4], (R2)
	ADD R5, R2, R2
	VST1 [V8.S4, V9.S4, V10.S4, V11.S4], (R2)
	ADD R5, R2, R2
	VST1 [V12.S4, V13.S4, V14.S4, V15.S4], (R2)
	RET

// Widen complete 16-column feature rows by shifting the raw BF16 bits.
TEXT ·widenCheckpointBF16Panel(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD features+16(FP), R2
bf16_widen_loop:
	VLD1.P 32(R1), [V20.H8, V21.H8]
	WORD $0x2E613A90 // SHLL V16.4S, V20.4H, #16
	WORD $0x6E613A91 // SHLL2 V17.4S, V20.8H, #16
	WORD $0x2E613AB2 // SHLL V18.4S, V21.4H, #16
	WORD $0x6E613AB3 // SHLL2 V19.4S, V21.8H, #16
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R0)
	SUBS $1, R2, R2
	BNE bf16_widen_loop
	RET
