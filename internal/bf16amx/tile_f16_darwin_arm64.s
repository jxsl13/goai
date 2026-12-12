//go:build cgo

#include "textflag.h"

#define HALF_AMX_NOP3 WORD $0xD503201F; WORD $0xD503201F; WORD $0xD503201F
#define HALF_AMX_SET HALF_AMX_NOP3; WORD $0x00201220
#define HALF_AMX_CLR HALF_AMX_NOP3; WORD $0x00201221

// Quad loads bring in four features per 256-byte panel step.
// The weight panel orders columns so storing the two Z registers in
// succession writes one output row in ordinary column order.
// The pair store requires 128-byte alignment. https://github.com/corsix/amx/blob/main/ldst.md
TEXT ·tileF16(SB), NOSPLIT, $0-48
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
	MOVD $0x0200000000000000, R5
	MOVD stride+32(FP), R6
	LSL $2, R6, R6
	MOVD rows+40(FP), R8
	TST $127, R2
	BNE half_unaligned_init
	MOVD $0x4000000000000000, R4
half_store:
	ORR R4, R2, R7
	WORD $0x002010A7 // stz pair
	ADD R6, R2, R2
	ADD R5, R4, R4
	SUBS $1, R8, R8
	BNE half_store
	B half_finish
half_unaligned_init:
	MOVD $0, R4
	MOVD $0x0100000000000000, R9
half_unaligned_store:
	ORR R4, R2, R7
	WORD $0x002010A7 // stz, first 16 columns
	ADD $64, R7, R7
	ORR R9, R7, R7
	WORD $0x002010A7 // stz, last 16 columns
	ADD R6, R2, R2
	ADD R5, R4, R4
	SUBS $1, R8, R8
	BNE half_unaligned_store
half_finish:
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


// Shift the bit patterns left to drop the sign bit. The unsigned
// maximum then identifies any value with an all-ones exponent.
TEXT ·finiteF32Blocks(SB), NOSPLIT, $0-17
	MOVD output+0(FP), R0
	MOVD count+8(FP), R1
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	CBZ R1, finite_reduce
finite_loop:
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VSHL $1, V0.S4, V0.S4
	VSHL $1, V1.S4, V1.S4
	VSHL $1, V2.S4, V2.S4
	VSHL $1, V3.S4, V3.S4
	VUMAX V0.S4, V8.S4, V8.S4
	VUMAX V1.S4, V9.S4, V9.S4
	VUMAX V2.S4, V10.S4, V10.S4
	VUMAX V3.S4, V11.S4, V11.S4
	SUBS $16, R1, R1
	BNE finite_loop
finite_reduce:
	VUMAX V9.S4, V8.S4, V8.S4
	VUMAX V11.S4, V10.S4, V10.S4
	VUMAX V10.S4, V8.S4, V8.S4
	VUMAXV V8.S4, V8
	VMOV V8.S[0], R2
	MOVD $0xff000000, R3
	CMP R3, R2
	CSET LO, R0
	MOVB R0, ret+16(FP)
	RET
