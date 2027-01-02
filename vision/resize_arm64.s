//go:build !purego

#include "textflag.h"
#include "go_asm.h"

// Each horizontal tap covers a positive multiple of eight samples.
// Load the channel vectors separately, accumulate signed 22-bit fixed
// point weights in int32, then reduce each channel into one lane.
TEXT ·rgb8(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD taps+16(FP), R2
	MOVD count+24(FP), R3
	MOVD step+32(FP), R4
	MOVD $2097152, R10
	VDUP R10, V20.S4
rgbNext:
	MOVD bicubicTap_start(R2), R5
	MOVD bicubicTap_weights(R2), R6
	MOVD bicubicTap_weights+8(R2), R7
	ADD $bicubicTap__size, R2
	MADD R4, R1, R5, R5
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
rgbLoop:
	CMP $4, R4
	BNE three
	VLD4.P 32(R5), [V4.B8, V5.B8, V6.B8, V7.B8]
	B rgbLoaded
three:
	VLD3.P 24(R5), [V4.B8, V5.B8, V6.B8]
rgbLoaded:
	VLD1.P 32(R6), [V8.S4, V9.S4]
	VUXTL V4.B8, V4.H8
	VUXTL V5.B8, V5.H8
	VUXTL V6.B8, V6.H8
	VUXTL V4.H4, V10.S4
	VUXTL V5.H4, V11.S4
	VUXTL V6.H4, V12.S4
	VUXTL2 V4.H8, V13.S4
	VUXTL2 V5.H8, V14.S4
	VUXTL2 V6.H8, V15.S4
	VMLA V8.S4, V10.S4, V0.S4
	VMLA V8.S4, V11.S4, V1.S4
	VMLA V8.S4, V12.S4, V2.S4
	VMLA V9.S4, V13.S4, V0.S4
	VMLA V9.S4, V14.S4, V1.S4
	VMLA V9.S4, V15.S4, V2.S4
	SUBS $8, R7
	BNE rgbLoop
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V2.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	VADD V20.S4, V0.S4, V0.S4
	VSHRN $16, V0.S4, V0.H4
	WORD $0x2f0a8400 // SQSHRUN V0.8B, V0.8H, #6
	VST1.P V0.H[0], 2(R0)
	VST1.P V0.B[2], 1(R0)
	SUBS $1, R3
	BNE rgbNext
	RET

// Four grayscale rows share the weights and a pairwise reduction.
TEXT ·gray4(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD taps+16(FP), R2
	MOVD count+24(FP), R3
	MOVD stride+32(FP), R4
	MOVD $2097152, R10
	VDUP R10, V20.S4
	ADD R0, R3, R11
	ADD R11, R3, R12
	ADD R12, R3, R13
grayNext:
	MOVD bicubicTap_start(R2), R5
	MOVD bicubicTap_weights(R2), R6
	MOVD bicubicTap_weights+8(R2), R7
	ADD $bicubicTap__size, R2
	ADD R1, R5
	ADD R5, R4, R8
	ADD R8, R4, R9
	ADD R9, R4, R10
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
grayLoop:
	VLD1.P 8(R5), [V4.B8]
	VLD1.P 8(R8), [V5.B8]
	VLD1.P 8(R9), [V6.B8]
	VLD1.P 8(R10), [V7.B8]
	VLD1.P 32(R6), [V8.S4, V9.S4]
	VUXTL V4.B8, V4.H8
	VUXTL V5.B8, V5.H8
	VUXTL V6.B8, V6.H8
	VUXTL V7.B8, V7.H8
	VUXTL V4.H4, V10.S4
	VUXTL V5.H4, V11.S4
	VUXTL V6.H4, V12.S4
	VUXTL V7.H4, V13.S4
	VUXTL2 V4.H8, V14.S4
	VUXTL2 V5.H8, V15.S4
	VUXTL2 V6.H8, V16.S4
	VUXTL2 V7.H8, V17.S4
	VMLA V8.S4, V10.S4, V0.S4
	VMLA V8.S4, V11.S4, V1.S4
	VMLA V8.S4, V12.S4, V2.S4
	VMLA V8.S4, V13.S4, V3.S4
	VMLA V9.S4, V14.S4, V0.S4
	VMLA V9.S4, V15.S4, V1.S4
	VMLA V9.S4, V16.S4, V2.S4
	VMLA V9.S4, V17.S4, V3.S4
	SUBS $8, R7
	BNE grayLoop
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	VADD V20.S4, V0.S4, V0.S4
	VSHRN $16, V0.S4, V0.H4
	WORD $0x2f0a8400 // SQSHRUN V0.8B, V0.8H, #6
	VST1.P V0.B[0], 1(R0)
	VST1.P V0.B[1], 1(R11)
	VST1.P V0.B[2], 1(R12)
	VST1.P V0.B[3], 1(R13)
	SUBS $1, R3
	BNE grayNext
	RET

// Keep 16 vertical sums in registers. Recompute the last 16 bytes
// for a partial block so reads and writes stay inside each row.
TEXT ·vertical16(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD width+24(FP), R3
	MOVD count+32(FP), R4
	MOVD $2097152, R10
	VDUP R10, V20.S4
	MOVD ZR, R5
verticalNext:
	ADD R1, R5, R6
	MOVD R2, R7
	MOVD R4, R8
	VMOV V20.B16, V0.B16
	VMOV V20.B16, V1.B16
	VMOV V20.B16, V2.B16
	VMOV V20.B16, V3.B16
verticalLoop:
	VLD1 (R6), [V4.B16]
	ADD R3, R6
	VLD1R.P 4(R7), [V9.S4]
	VUXTL V4.B8, V5.H8
	VUXTL2 V4.B16, V6.H8
	VUXTL V5.H4, V10.S4
	VUXTL2 V5.H8, V11.S4
	VUXTL V6.H4, V12.S4
	VUXTL2 V6.H8, V13.S4
	VMLA V9.S4, V10.S4, V0.S4
	VMLA V9.S4, V11.S4, V1.S4
	VMLA V9.S4, V12.S4, V2.S4
	VMLA V9.S4, V13.S4, V3.S4
	SUBS $1, R8
	BNE verticalLoop
	VSHRN $16, V0.S4, V0.H4
	VSHRN2 $16, V1.S4, V0.H8
	VSHRN $16, V2.S4, V1.H4
	VSHRN2 $16, V3.S4, V1.H8
	WORD $0x2f0a8400 // SQSHRUN V0.8B, V0.8H, #6
	WORD $0x6f0a8420 // SQSHRUN2 V0.16B, V1.8H, #6
	ADD R0, R5, R9
	VST1 [V0.B16], (R9)
	ADD $16, R5
	CMP R3, R5
	BEQ verticalDone
	SUB $16, R3, R9
	CMP R9, R5
	CSEL GT, R9, R5, R5
	B verticalNext
verticalDone:
	RET

// Interleave 16 pixels at a time for gray expansion or alpha removal.
TEXT ·pack16(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	MOVD channels+24(FP), R3
	CMP $1, R3
	BEQ gray
rgba:
	VLD4.P 64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VST3.P [V0.B16, V1.B16, V2.B16], 48(R0)
	SUBS $16, R2
	BNE rgba
	RET
gray:
	VLD1.P 16(R1), [V0.B16]
	VMOV V0.B16, V1.B16
	VMOV V0.B16, V2.B16
	VST3.P [V0.B16, V1.B16, V2.B16], 48(R0)
	SUBS $16, R2
	BNE gray
	RET
