//go:build !purego && !race

#include "textflag.h"

#include "pcm_scale.h"

// Toggle the sign bit to subtract the unsigned PCM bias, then
// sign-extend before summing pairs.
TEXT ·pcm8Rows(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD channels+24(FP), R3
	MOVD $128, R4
	VDUP R4, V17.B16
block8:
	VLD1.P 16(R1), [V0.B16]
	VEOR V17.B16, V0.B16, V0.B16
	CMP $1, R3
	BEQ mono8
	WORD $0x4e202801 // SADDLP V1.8H, V0.16B
	VSXTL V1.H4, V4.S4
	VSXTL2 V1.H8, V5.S4
	PCM_SCALE(4, 8)
	PCM_SCALE(5, 8)
	VST1.P [V4.S4, V5.S4], 32(R0)
	B next8
mono8:
	VSXTL V0.B8, V1.H8
	VSXTL2 V0.B16, V2.H8
	VSXTL V1.H4, V4.S4
	VSXTL2 V1.H8, V5.S4
	VSXTL V2.H4, V6.S4
	VSXTL2 V2.H8, V7.S4
	PCM_SCALE(4, 7)
	PCM_SCALE(5, 7)
	PCM_SCALE(6, 7)
	PCM_SCALE(7, 7)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
next8:
	SUBS $1, R2
	BNE block8
	RET

// Each lookup inserts a zero byte below the three sample bytes.
// Loading exactly 48 bytes keeps the final group within the chunk.
DATA ·pcm24Mask+0(SB)/8, $0x050403ff020100ff
DATA ·pcm24Mask+8(SB)/8, $0x0b0a09ff080706ff
DATA ·pcm24Mask+16(SB)/8, $0x11100fff0e0d0cff
DATA ·pcm24Mask+24(SB)/8, $0x171615ff141312ff
DATA ·pcm24Mask+32(SB)/8, $0x1d1c1bff1a1918ff
DATA ·pcm24Mask+40(SB)/8, $0x232221ff201f1eff
DATA ·pcm24Mask+48(SB)/8, $0x292827ff262524ff
DATA ·pcm24Mask+56(SB)/8, $0x2f2e2dff2c2b2aff
GLOBL ·pcm24Mask(SB), RODATA|NOPTR, $64

TEXT ·pcm24Rows(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD channels+24(FP), R3
	MOVD $·pcm24Mask(SB), R4
	VLD1 (R4), [V8.B16, V9.B16, V10.B16, V11.B16]
block24:
	VLD1.P 48(R1), [V0.B16, V1.B16, V2.B16]
	VTBL V8.B16, [V0.B16, V1.B16, V2.B16], V4.B16
	VTBL V9.B16, [V0.B16, V1.B16, V2.B16], V5.B16
	VTBL V10.B16, [V0.B16, V1.B16, V2.B16], V6.B16
	VTBL V11.B16, [V0.B16, V1.B16, V2.B16], V7.B16
	CMP $1, R3
	BEQ mono24
	// Halving the aligned integers loses no bits and prevents overflow.
	VSSHR $1, V4.S4, V4.S4
	VSSHR $1, V5.S4, V5.S4
	VSSHR $1, V6.S4, V6.S4
	VSSHR $1, V7.S4, V7.S4
	VADDP V5.S4, V4.S4, V4.S4
	VADDP V7.S4, V6.S4, V5.S4
	PCM_SCALE(4, 31)
	PCM_SCALE(5, 31)
	VST1.P [V4.S4, V5.S4], 32(R0)
	B next24
mono24:
	PCM_SCALE(4, 31)
	PCM_SCALE(5, 31)
	PCM_SCALE(6, 31)
	PCM_SCALE(7, 31)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
next24:
	SUBS $1, R2
	BNE block24
	RET

TEXT ·pcm32Rows(SB), NOSPLIT, $0-40
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD channels+24(FP), R3
	MOVD kind+32(FP), R4
	VEOR V17.B16, V17.B16, V17.B16
	CMP $1, R3
	BNE stereo32
mono32:
	VLD1.P 32(R1), [V0.S4, V1.S4]
	CMP $1, R4
	BNE float32
	PCM_SCALE(0, 31)
	PCM_SCALE(1, 31)
	B store32
float32:
	// Match accumulation starting from positive zero.
	VFADD V17.S4, V0.S4, V0.S4
	VFADD V17.S4, V1.S4, V1.S4
store32:
	VST1.P [V0.S4, V1.S4], 32(R0)
	SUBS $1, R2
	BNE mono32
	RET
stereo32:
	MOVD $0x3fe0000000000000, R5 // 0.5
	CMP $1, R4
	BNE pairScale
	MOVD $0x3df0000000000000, R5 // 2^-32
pairScale:
	VDUP R5, V16.D2
pair32:
	VLD1.P 32(R1), [V0.S4, V1.S4]
	CMP $1, R4
	BNE floatPair
	VSXTL V0.S2, V2.D2
	VSXTL2 V0.S4, V3.D2
	VSXTL V1.S2, V4.D2
	VSXTL2 V1.S4, V5.D2
	VADDP V3.D2, V2.D2, V2.D2
	VADDP V5.D2, V4.D2, V3.D2
	VSCVTF V2.D2, V2.D2
	VSCVTF V3.D2, V3.D2
	B average
floatPair:
	VFCVTL V0.S2, V2.D2
	VFCVTL2 V0.S4, V3.D2
	VFCVTL V1.S2, V4.D2
	VFCVTL2 V1.S4, V5.D2
	VFADDP V3.D2, V2.D2, V2.D2
	VFADDP V5.D2, V4.D2, V3.D2
	VFADD V17.D2, V2.D2, V2.D2
	VFADD V17.D2, V3.D2, V3.D2
average:
	VFMUL V16.D2, V2.D2, V2.D2
	VFMUL V16.D2, V3.D2, V3.D2
	VFCVTN V2.D2, V0.S2
	VFCVTN2 V3.D2, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUBS $1, R2
	BNE pair32
	RET

// Two six-channel frames. Gather the first four channels of each
// frame and place the last two pairs together in the third vector.
DATA ·pcmSixMask+0(SB)/8, $0x050403ff020100ff
DATA ·pcmSixMask+8(SB)/8, $0x0b0a09ff080706ff
DATA ·pcmSixMask+16(SB)/8, $0x171615ff141312ff
DATA ·pcmSixMask+24(SB)/8, $0x1d1c1bff1a1918ff
DATA ·pcmSixMask+32(SB)/8, $0x11100fff0e0d0cff
DATA ·pcmSixMask+40(SB)/8, $0x232221ff201f1eff
GLOBL ·pcmSixMask(SB), RODATA|NOPTR, $48

TEXT ·pcm24Six(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD src+8(FP), R1
	MOVD pairs+16(FP), R2
	FMOVD denom+24(FP), F16
	VDUP V16.D[0], V16.D2
	MOVD $·pcmSixMask(SB), R3
	VLD1 (R3), [V8.B16, V9.B16, V10.B16]
pair:
	VLD1.P 32(R1), [V0.B16, V1.B16]
	FMOVS (R1), F2
	ADD $4, R1
	VTBL V8.B16, [V0.B16, V1.B16, V2.B16], V3.B16
	VTBL V9.B16, [V0.B16, V1.B16, V2.B16], V4.B16
	VTBL V10.B16, [V0.B16, V1.B16, V2.B16], V5.B16
	VSSHR $8, V3.S4, V3.S4
	VSSHR $8, V4.S4, V4.S4
	VSSHR $8, V5.S4, V5.S4
	VADDP V4.S4, V3.S4, V3.S4
	VADDP V5.S4, V5.S4, V5.S4
	VADDP V3.S4, V3.S4, V3.S4
	VADD V5.S4, V3.S4, V3.S4
	VSXTL V3.S2, V3.D2
	VSCVTF V3.D2, V3.D2
	VFDIV V16.D2, V3.D2, V3.D2
	VFCVTN V3.D2, V3.S2
	VST1.P [V3.S2], 8(R0)
	SUBS $1, R2
	BNE pair
	RET
