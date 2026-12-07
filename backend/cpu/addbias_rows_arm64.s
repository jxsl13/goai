#include "textflag.h"

// The destination may exactly alias the matrix input. A single-row call
// may also alias bias because there are no later rows that reread it.
TEXT ·addBiasRowsF64NEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD bias+16(FP), R2
	MOVD rows+24(FP), R3
	MOVD cols+32(FP), R4
	LSR $3, R4, R4

row64:
	MOVD R2, R5
	MOVD R4, R6

columns64:
	VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R5), [V4.D2, V5.D2, V6.D2, V7.D2]
	WORD $0x4e64d400 // FADD V0.2D, V0.2D, V4.2D
	WORD $0x4e65d421 // FADD V1.2D, V1.2D, V5.2D
	WORD $0x4e66d442 // FADD V2.2D, V2.2D, V6.2D
	WORD $0x4e67d463 // FADD V3.2D, V3.2D, V7.2D
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	SUBS $1, R6, R6
	BNE columns64
	SUBS $1, R3, R3
	BNE row64
	RET

TEXT ·addBiasRowsF32NEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD bias+16(FP), R2
	MOVD rows+24(FP), R3
	MOVD cols+32(FP), R4
	LSR $4, R4, R4

row32:
	MOVD R2, R5
	MOVD R4, R6

columns32:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	WORD $0x4e24d400 // FADD V0.4S, V0.4S, V4.4S
	WORD $0x4e25d421 // FADD V1.4S, V1.4S, V5.4S
	WORD $0x4e26d442 // FADD V2.4S, V2.4S, V6.4S
	WORD $0x4e27d463 // FADD V3.4S, V3.4S, V7.4S
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS $1, R6, R6
	BNE columns32
	SUBS $1, R3, R3
	BNE row32
	RET
