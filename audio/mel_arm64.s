//go:build !purego

#include "textflag.h"

// Widen before weighting, eight of the 400 samples per iteration.
TEXT ·melWindow(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD $50, R3
window:
	VLD1.P 32(R1), [V0.S4, V1.S4]
	VLD1.P 64(R2), [V2.D2, V3.D2, V4.D2, V5.D2]
	VFCVTL V0.S2, V6.D2
	VFCVTL2 V0.S4, V7.D2
	VFCVTL V1.S2, V8.D2
	VFCVTL2 V1.S4, V9.D2
	VFMUL V2.D2, V6.D2, V6.D2
	VFMUL V3.D2, V7.D2, V7.D2
	VFMUL V4.D2, V8.D2, V8.D2
	VFMUL V5.D2, V9.D2, V9.D2
	VST1.P [V6.D2, V7.D2, V8.D2, V9.D2], 64(R0)
	SUBS $1, R3
	BNE window
	RET

TEXT ·melNormalize16(SB), NOSPLIT, $0-20
	MOVD row+0(FP), R0
	MOVD blocks+8(FP), R1
	FMOVS floor+16(FP), F4
	FMOVS $4.0, F5
	FMOVS $0.25, F6
	VDUP V4.S[0], V4.S4
	VDUP V5.S[0], V5.S4
	VDUP V6.S[0], V6.S4
normalize:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMAX V4.S4, V0.S4, V0.S4
	VFMAX V4.S4, V1.S4, V1.S4
	VFMAX V4.S4, V2.S4, V2.S4
	VFMAX V4.S4, V3.S4, V3.S4
	VFADD V5.S4, V0.S4, V0.S4
	VFADD V5.S4, V1.S4, V1.S4
	VFADD V5.S4, V2.S4, V2.S4
	VFADD V5.S4, V3.S4, V3.S4
	VFMUL V6.S4, V0.S4, V0.S4
	VFMUL V6.S4, V1.S4, V1.S4
	VFMUL V6.S4, V2.S4, V2.S4
	VFMUL V6.S4, V3.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS $1, R1
	BNE normalize
	RET

// Count whole trailing blocks of 16 zeros. Discard only the sign bits
// so negative zero is silent and even the smallest subnormal stops us.
TEXT ·melZeroTail(SB), NOSPLIT, $0-24
	MOVD end+0(FP), R0
	MOVD blocks+8(FP), R1
	MOVD $0, R2
tail:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VORR V1.B16, V0.B16, V0.B16
	VORR V3.B16, V2.B16, V2.B16
	VORR V2.B16, V0.B16, V0.B16
	VSHL $1, V0.S4, V0.S4
	VMOV V0.D[0], R3
	VMOV V0.D[1], R4
	ORR R3, R4, R3
	CBNZ R3, done
	ADD $1, R2
	SUB $64, R0
	SUBS $1, R1
	BNE tail
done:
	MOVD R2, ret+16(FP)
	RET

// Store a constant spectrum without rereading the destination.
TEXT ·melFill16(SB), NOSPLIT, $0-20
	MOVD row+0(FP), R0
	MOVD blocks+8(FP), R1
	FMOVS value+16(FP), F0
	VDUP V0.S[0], V0.S4
	VMOV V0.B16, V1.B16
	VMOV V0.B16, V2.B16
	VMOV V0.B16, V3.B16
fill:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS $1, R1
	BNE fill
	RET
