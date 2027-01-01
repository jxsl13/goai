//go:build !purego

#include "textflag.h"
#include "pcm_scale.h"

// Convert eight mono frames or eight stereo pairs. Widen signed PCM
// before adding channels so all sums fit, including -32768 + -32768.
TEXT ·pcm16Rows(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD channels+24(FP), R3
	CMP $1, R3
	BNE stereo
mono:
	VLD1.P 16(R1), [V0.H8]
	VSXTL V0.H4, V2.S4
	VSXTL2 V0.H8, V3.S4
	PCM_SCALE(2, 15)
	PCM_SCALE(3, 15)
	VST1.P [V2.S4, V3.S4], 32(R0)
	SUBS $1, R2
	BNE mono
	RET
stereo:
	VLD1.P 32(R1), [V0.H8, V1.H8]
	WORD $0x4e602802 // SADDLP V2.4S, V0.8H
	WORD $0x4e602823 // SADDLP V3.4S, V1.8H
	PCM_SCALE(2, 16)
	PCM_SCALE(3, 16)
	VST1.P [V2.S4, V3.S4], 32(R0)
	SUBS $1, R2
	BNE stereo
	RET
