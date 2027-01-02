//go:build !purego

#include "textflag.h"
#include "go_asm.h"

// USDOT Vd.4S, Vn.16B, Vm.16B. Requires FEAT_I8MM.
#define DOT(d,n,m) WORD $(0x4e809c00 | (m)<<16 | (n)<<5 | (d))

TEXT ·rgbDots(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD taps+16(FP), R2
	MOVD count+24(FP), R3
	MOVD step+32(FP), R4
	MOVD $2097152, R10
	VDUP R10, V20.S4
	MOVD $256, R10
	VDUP R10, V21.S4
	MOVD $65536, R10
	VDUP R10, V22.S4
pixel:
	MOVD bicubicTap_start(R2), R5
	MOVD bicubicTap_weights(R2), R6
	MOVD bicubicTap_weights+8(R2), R7
	ADD $bicubicTap__size, R2
	MADD R4, R1, R5, R5
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
block:
	CMP $16, R7
	BLT tail
	VLD1 (R6), [V16.B16, V17.B16, V18.B16]
	ADD $64, R6
	CMP $4, R4
	BNE rgb
	VLD4.P 64(R5), [V10.B16, V11.B16, V12.B16, V13.B16]
	B accumulate
rgb:
	VLD3.P 48(R5), [V10.B16, V11.B16, V12.B16]
	B accumulate
tail:
	VLD1 (R6), [V16.B8, V17.B8, V18.B8]
	CMP $4, R4
	BNE rgbTail
	VLD4 (R5), [V10.B8, V11.B8, V12.B8, V13.B8]
	B accumulate
rgbTail:
	VLD3 (R5), [V10.B8, V11.B8, V12.B8]
accumulate:
	DOT(0,10,16)
	DOT(1,11,16)
	DOT(2,12,16)
	DOT(3,10,17)
	DOT(4,11,17)
	DOT(5,12,17)
	DOT(6,10,18)
	DOT(7,11,18)
	DOT(8,12,18)
	SUBS $16, R7
	BGT block
	// Reconstruct each sum modulo 2^32 before the ordinary rounding.
	VMLA V21.S4, V3.S4, V0.S4
	VMLA V21.S4, V4.S4, V1.S4
	VMLA V21.S4, V5.S4, V2.S4
	VMLA V22.S4, V6.S4, V0.S4
	VMLA V22.S4, V7.S4, V1.S4
	VMLA V22.S4, V8.S4, V2.S4
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V2.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	VADD V20.S4, V0.S4, V0.S4
	VSHRN $16, V0.S4, V0.H4
	WORD $0x2f0a8400 // SQSHRUN V0.8B, V0.8H, #6
	VST1.P V0.H[0], 2(R0)
	VST1.P V0.B[2], 1(R0)
	SUBS $1, R3
	BNE pixel
	RET
