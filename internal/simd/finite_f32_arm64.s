#include "textflag.h"

// Shift the bit patterns left to drop the sign bit. The unsigned
// maximum then identifies any value with an all-ones exponent.
TEXT ·finiteF32Blocks(SB), NOSPLIT, $0-17
	MOVD input+0(FP), R0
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
