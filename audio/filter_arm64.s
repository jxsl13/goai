//go:build !purego

#include "textflag.h"

// Eight adjacent outputs share a stream of float32 samples. Each vector
// lane performs the scalar float64 multiply-add sequence for one output.
TEXT ·convolve8(SB), NOSPLIT, $0-32
	MOVD out+0(FP), R0
	MOVD samples+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD taps+24(FP), R3
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
tap:
	VLD1R.P 4(R1), [V4.S2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VFCVTL V4.S2, V4.D2
	VFMLA V4.D2, V5.D2, V0.D2
	VFMLA V4.D2, V6.D2, V1.D2
	VFMLA V4.D2, V7.D2, V2.D2
	VFMLA V4.D2, V8.D2, V3.D2
	SUBS $1, R3
	BNE tap
	VFCVTN V0.D2, V0.S2
	VFCVTN2 V1.D2, V0.S4
	VFCVTN V2.D2, V1.S2
	VFCVTN2 V3.D2, V1.S4
	VST1 [V0.S4, V1.S4], (R0)
	RET

// When the phase pattern repeats after eight outputs, two windows
// share each coefficient vector. No tap reordering is needed.
TEXT ·convolve16(SB), NOSPLIT, $0-40
	MOVD out+0(FP), R0
	MOVD samples+8(FP), R1
	MOVD weights+16(FP), R2
	MOVD taps+24(FP), R3
	MOVD step+32(FP), R4
	ADD R4<<2, R1, R4
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
pair:
	VLD1R.P 4(R1), [V4.S2]
	VLD1R.P 4(R4), [V9.S2]
	VLD1.P 64(R2), [V5.D2, V6.D2, V7.D2, V8.D2]
	VFCVTL V4.S2, V4.D2
	VFCVTL V9.S2, V9.D2
	VFMLA V4.D2, V5.D2, V0.D2
	VFMLA V4.D2, V6.D2, V1.D2
	VFMLA V4.D2, V7.D2, V2.D2
	VFMLA V4.D2, V8.D2, V3.D2
	VFMLA V9.D2, V5.D2, V10.D2
	VFMLA V9.D2, V6.D2, V11.D2
	VFMLA V9.D2, V7.D2, V12.D2
	VFMLA V9.D2, V8.D2, V13.D2
	SUBS $1, R3
	BNE pair
	VFCVTN V0.D2, V0.S2
	VFCVTN2 V1.D2, V0.S4
	VFCVTN V2.D2, V1.S2
	VFCVTN2 V3.D2, V1.S4
	VFCVTN V10.D2, V2.S2
	VFCVTN2 V11.D2, V2.S4
	VFCVTN V12.D2, V3.S2
	VFCVTN2 V13.D2, V3.S4
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R0)
	RET
