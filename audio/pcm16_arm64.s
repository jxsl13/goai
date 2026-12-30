//go:build !purego

#include "textflag.h"

// Convert eight mono frames or eight stereo pairs. Widen signed PCM
// before adding channels so all sums fit, including -32768 + -32768.
#define STORE() \
	VSCVTF V2.S4, V2.S4; \
	VSCVTF V3.S4, V3.S4; \
	VFMUL V6.S4, V2.S4, V2.S4; \
	VFMUL V6.S4, V3.S4, V3.S4; \
	VST1.P [V2.S4, V3.S4], 32(R0)

TEXT ·pcm16Rows(SB), NOSPLIT, $0-36
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD channels+24(FP), R3
	FMOVS scale+32(FP), F6
	VDUP V6.S[0], V6.S4
	CMP $1, R3
	BNE stereo
mono:
	VLD1.P 16(R1), [V0.H8]
	VSXTL V0.H4, V2.S4
	VSXTL2 V0.H8, V3.S4
	STORE()
	SUBS $1, R2
	BNE mono
	RET
stereo:
	VLD1.P 32(R1), [V0.H8, V1.H8]
	VSXTL V0.H4, V2.S4
	VSXTL2 V0.H8, V3.S4
	VSXTL V1.H4, V4.S4
	VSXTL2 V1.H8, V5.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V5.S4, V4.S4, V3.S4
	STORE()
	SUBS $1, R2
	BNE stereo
	RET
