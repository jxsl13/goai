//go:build cgo

#include "textflag.h"

#define HALF_AMX_NOP3 WORD $0xD503201F; WORD $0xD503201F; WORD $0xD503201F
#define HALF_AMX_SET HALF_AMX_NOP3; WORD $0x00201220
#define HALF_AMX_CLR HALF_AMX_NOP3; WORD $0x00201221

// Quad loads bring in four features per 256-byte panel step.
// The widening instruction stores even and odd columns in separate Z rows.
TEXT ·tileF16(SB), NOSPLIT, $0-32
	MOVD activation+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	LSR $2, R3, R3
	ORR $0x5000000000000000, R0, R0
	ORR $0x5000000000000000, R1, R1
	MOVD $0x4000000000000000, R10
	MOVD $0x4000000000010040, R11
	MOVD $0x4000000000020080, R12
	MOVD $0x40000000000300C0, R13
	HALF_AMX_SET
half_loop:
	WORD $0x00201020 // ldy quad, Y0–Y3
	WORD $0x00201001 // ldx quad, X0–X3
	WORD $0x002011EA // fma16 widening, feature 0
	WORD $0x002011EB // fma16 widening, feature 1
	WORD $0x002011EC // fma16 widening, feature 2
	WORD $0x002011ED // fma16 widening, feature 3
	ADD $256, R0, R0
	ADD $256, R1, R1
	SUBS $1, R3, R3
	BNE half_loop
	MOVD $0x4000000000000000, R4
	MOVD $0x0200000000000000, R5
	MOVD $32, R6
half_store:
	ORR R4, R2, R7
	WORD $0x002010A7 // stz pair
	ADD $128, R2, R2
	ADD R5, R4, R4
	SUBS $1, R6, R6
	BNE half_store
	HALF_AMX_CLR
	RET

// Pack four adjacent logical rows of a 32-lane half panel.
TEXT ·packF16Four(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD k+16(FP), R2
	LSL $2, R2, R3
	ADD R3, R1, R4
	ADD R3, R4, R5
	ADD R3, R5, R6
	LSR $2, R2, R2
	MOVD $64, R7 // byte stride between features
pack_half_loop:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R4), [V1.S4]
	VLD1.P 16(R5), [V2.S4]
	VLD1.P 16(R6), [V3.S4]
	VZIP1 V1.S4, V0.S4, V4.S4
	VZIP1 V3.S4, V2.S4, V5.S4
	VZIP2 V1.S4, V0.S4, V6.S4
	VZIP2 V3.S4, V2.S4, V7.S4
	VZIP1 V5.D2, V4.D2, V8.D2
	VZIP2 V5.D2, V4.D2, V9.D2
	VZIP1 V7.D2, V6.D2, V10.D2
	VZIP2 V7.D2, V6.D2, V11.D2
	WORD $0x0E216908 // fcvtn v8.4h, v8.4s
	WORD $0x0E216929 // fcvtn v9.4h, v9.4s
	WORD $0x0E21694A // fcvtn v10.4h, v10.4s
	WORD $0x0E21696B // fcvtn v11.4h, v11.4s
	VST1.P [V8.H4], (R0)(R7)
	VST1.P [V9.H4], (R0)(R7)
	VST1.P [V10.H4], (R0)(R7)
	VST1.P [V11.H4], (R0)(R7)
	SUBS $1, R2, R2
	BNE pack_half_loop
	RET

// Store the valid tile rows in column order. AMX returns the even and odd
// columns as two consecutive 16-float halves in each scratch row.
TEXT ·unpackF16Tile(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD stride+16(FP), R2
	MOVD rows+24(FP), R3
	LSL $2, R2, R2
unpackRows:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VZIP1 V4.S4, V0.S4, V8.S4
	VZIP2 V4.S4, V0.S4, V9.S4
	VZIP1 V5.S4, V1.S4, V10.S4
	VZIP2 V5.S4, V1.S4, V11.S4
	VZIP1 V6.S4, V2.S4, V12.S4
	VZIP2 V6.S4, V2.S4, V13.S4
	VZIP1 V7.S4, V3.S4, V14.S4
	VZIP2 V7.S4, V3.S4, V15.S4
	MOVD R0, R4
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R4)
	VST1 [V12.S4, V13.S4, V14.S4, V15.S4], (R4)
	ADD R2, R0, R0
	SUBS $1, R3, R3
	BNE unpackRows
	RET
