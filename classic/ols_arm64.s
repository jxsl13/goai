//go:build !purego && !race

#include "textflag.h"

// Eight validated Go slice headers (24 bytes each). Interleave two
// consecutive features from each pair of rows and accumulate in order.
TEXT ·olsDot8(SB), NOSPLIT, $0-48
	MOVD out+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD coef+16(FP), R2
	MOVD groups+24(FP), R3
	MOVD width+32(FP), R4
	MOVD bias+40(FP), R5
	VDUP R5, V20.D2
	LSR $1, R4
group:
	MOVD (R1), R6
	MOVD 24(R1), R7
	MOVD 48(R1), R8
	MOVD 72(R1), R9
	MOVD 96(R1), R10
	MOVD 120(R1), R11
	MOVD 144(R1), R12
	MOVD 168(R1), R13
	MOVD R2, R14
	MOVD R4, R15
	VMOV V20.B16, V0.B16
	VMOV V20.B16, V1.B16
	VMOV V20.B16, V2.B16
	VMOV V20.B16, V3.B16
feature:
	VLD1.P 16(R6), [V4.D2]
	VLD1.P 16(R7), [V5.D2]
	VLD1.P 16(R8), [V6.D2]
	VLD1.P 16(R9), [V7.D2]
	VLD1.P 16(R10), [V8.D2]
	VLD1.P 16(R11), [V9.D2]
	VLD1.P 16(R12), [V10.D2]
	VLD1.P 16(R13), [V11.D2]
	VLD1R.P 8(R14), [V21.D2]
	VLD1R.P 8(R14), [V22.D2]
	VZIP1 V5.D2, V4.D2, V12.D2
	VZIP1 V7.D2, V6.D2, V13.D2
	VZIP1 V9.D2, V8.D2, V14.D2
	VZIP1 V11.D2, V10.D2, V15.D2
	VZIP2 V5.D2, V4.D2, V16.D2
	VZIP2 V7.D2, V6.D2, V17.D2
	VZIP2 V9.D2, V8.D2, V18.D2
	VZIP2 V11.D2, V10.D2, V19.D2
	VFMLA V21.D2, V12.D2, V0.D2
	VFMLA V21.D2, V13.D2, V1.D2
	VFMLA V21.D2, V14.D2, V2.D2
	VFMLA V21.D2, V15.D2, V3.D2
	VFMLA V22.D2, V16.D2, V0.D2
	VFMLA V22.D2, V17.D2, V1.D2
	VFMLA V22.D2, V18.D2, V2.D2
	VFMLA V22.D2, V19.D2, V3.D2
	SUBS $1, R15
	BNE feature
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	ADD $192, R1
	SUBS $1, R3
	BNE group
	RET

// Count shared bits in groups of eight words. Reduce each byte
// accumulator after at most 31 groups so that no lane exceeds 248.
TEXT ·olsShared(SB), NOSPLIT, $0-32
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD groups+16(FP), R2
	MOVD $0, R3
block:
	MOVD $31, R4
	CMP R4, R2
	CSEL LT, R2, R4, R4
	SUB R4, R2
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
common:
	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	VLD1.P 64(R1), [V8.B16, V9.B16, V10.B16, V11.B16]
	VAND V8.B16, V4.B16, V4.B16
	VAND V9.B16, V5.B16, V5.B16
	VAND V10.B16, V6.B16, V6.B16
	VAND V11.B16, V7.B16, V7.B16
	VCNT V4.B16, V4.B16
	VCNT V5.B16, V5.B16
	VCNT V6.B16, V6.B16
	VCNT V7.B16, V7.B16
	VADD V4.B16, V0.B16, V0.B16
	VADD V5.B16, V1.B16, V1.B16
	VADD V6.B16, V2.B16, V2.B16
	VADD V7.B16, V3.B16, V3.B16
	SUBS $1, R4
	BNE common
	VUADDLV V0.B16, V0
	VUADDLV V1.B16, V1
	VUADDLV V2.B16, V2
	VUADDLV V3.B16, V3
	VADD V1.H8, V0.H8, V0.H8
	VADD V3.H8, V2.H8, V2.H8
	VADD V2.H8, V0.H8, V0.H8
	VMOV V0.H[0], R5
	ADD R5, R3
	CBNZ R2, block
	MOVD R3, ret+24(FP)
	RET

// Skip 16 zero features at once. Ignore signs of zeros and test
// magnitude bits directly to preserve subnormals and reject NaNs.
TEXT ·olsNonzero(SB), NOSPLIT, $0-32
	MOVD x+0(FP), R0
	MOVD indices+8(FP), R1
	MOVD n+16(FP), R2
	MOVD ZR, R3
	MOVD ZR, R4
	MOVD $0xffe0000000000000, R9
scan:
	SUB R3, R2, R5
	CMP $16, R5
	BLT tail
	VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	ADD $64, R0, R6
	VLD1 (R6), [V4.D2, V5.D2, V6.D2, V7.D2]
	VORR V1.B16, V0.B16, V0.B16
	VORR V3.B16, V2.B16, V2.B16
	VORR V5.B16, V4.B16, V4.B16
	VORR V7.B16, V6.B16, V6.B16
	VORR V2.B16, V0.B16, V0.B16
	VORR V6.B16, V4.B16, V4.B16
	VORR V4.B16, V0.B16, V0.B16
	VMOV V0.D[0], R6
	VMOV V0.D[1], R7
	ORR R7, R6, R6
	LSL $1, R6
	CBNZ R6, active
	ADD $128, R0
	ADD $16, R3
	B scan
active:
	MOVD $16, R5
tail:
	CBZ R5, done
scalar:
	MOVD.P 8(R0), R6
	LSL $1, R6
	CBZ R6, skip
	CMP R9, R6
	BHS reject
	CMP $32, R4
	BEQ reject
	MOVH.P R3, 2(R1)
	ADD $1, R4
skip:
	ADD $1, R3
	SUBS $1, R5
	BNE scalar
	B scan
reject:
	MOVD $-1, R4
done:
	MOVD R4, ret+24(FP)
	RET
