//go:build !purego && !race

#include "textflag.h"

// x is a positive multiple of 16 doubles. Return the only nonzero
// block's starting offset, len(x) if empty or -1 for multiple blocks.
TEXT ·hotBlock(SB), NOSPLIT, $0-32
	MOVD x_base+0(FP), R0
	MOVD x_len+8(FP), R1
	MOVD R1, R2
	MOVD ZR, R3
loop:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R0), [V4.D2, V5.D2, V6.D2, V7.D2]
	VORR V4.B16, V0.B16, V0.B16
	VORR V5.B16, V1.B16, V1.B16
	VORR V6.B16, V2.B16, V2.B16
	VORR V7.B16, V3.B16, V3.B16
	VORR V1.B16, V0.B16, V0.B16
	VORR V3.B16, V2.B16, V2.B16
	VORR V2.B16, V0.B16, V0.B16
	VMOV V0.D[0], R4
	VMOV V0.D[1], R5
	ORR R4, R5, R4
	CBZ R4, next
	CMP R1, R2
	BNE multiple
	MOVD R3, R2
next:
	ADD $16, R3, R3
	CMP R1, R3
	BLT loop
	MOVD R2, ret+24(FP)
	RET
multiple:
	MOVD $-1, R2
	MOVD R2, ret+24(FP)
	RET

// Scan complete rows with a positive multiple of eight actions. Stop
// before a short row or NaN so the ordered Go loop handles it.
TEXT ·policyBlocks(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD count+16(FP), R2
	MOVD width+24(FP), R3
	MOVD ZR, R4
row:
	LDP (R1), (R5, R6)
	CMP R3, R6
	BLT done
	MOVD R5, R7
	VLD1.P 64(R7), [V0.D2, V1.D2, V2.D2, V3.D2]
	SUBS $8, R3, R8
	BEQ eight
	VMOV V0.B16, V4.B16
	VMOV V1.B16, V5.B16
	VMOV V2.B16, V6.B16
	VMOV V3.B16, V7.B16
reduce:
	VLD1.P 64(R7), [V0.D2, V1.D2, V2.D2, V3.D2]
	VFMAX V0.D2, V4.D2, V4.D2
	VFMAX V1.D2, V5.D2, V5.D2
	VFMAX V2.D2, V6.D2, V6.D2
	VFMAX V3.D2, V7.D2, V7.D2
	SUBS $8, R8
	BNE reduce
	VFMAX V5.D2, V4.D2, V4.D2
	VFMAX V7.D2, V6.D2, V6.D2
	VFMAX V6.D2, V4.D2, V4.D2
	VFMAXP V4.D2, V4.D2, V4.D2
	MOVD ZR, R9
	B load
eight:
	VFMAX V1.D2, V0.D2, V4.D2
	VFMAX V3.D2, V2.D2, V6.D2
	VFMAX V6.D2, V4.D2, V4.D2
	VFMAXP V4.D2, V4.D2, V4.D2
	MOVD ZR, R9
	B match
load:
	VLD1.P 64(R5), [V0.D2, V1.D2, V2.D2, V3.D2]
match:
	// Reduce eight comparison masks to one byte per action in order.
	VFCMEQ V4.D2, V0.D2, V0.D2
	VFCMEQ V4.D2, V1.D2, V1.D2
	VFCMEQ V4.D2, V2.D2, V2.D2
	VFCMEQ V4.D2, V3.D2, V3.D2
	VUZP1 V1.S4, V0.S4, V0.S4
	VUZP1 V3.S4, V2.S4, V2.S4
	VUZP1 V2.H8, V0.H8, V0.H8
	VUZP1 V0.B16, V0.B16, V0.B16
	VMOV V0.D[0], R10
	CBNZ R10, found
	ADD $8, R9
	CMP R3, R9
	BLT load
	B done
found:
	RBIT R10, R10
	CLZ R10, R10
	ADD R10>>3, R9, R9
	MOVD.P R9, 8(R0)
	ADD $24, R1
	ADD $1, R4
	CMP R2, R4
	BLT row
done:
	MOVD R4, ret+32(FP)
	RET
