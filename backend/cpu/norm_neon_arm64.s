//go:build goexperiment.simd && arm64

#include "textflag.h"

// func rmsNormNormalizeF32BlocksNeon(out, x, gamma *float32, blocks int, inv float32)
TEXT ·rmsNormNormalizeF32BlocksNeon(SB), NOSPLIT, $0-36
	MOVD  out+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  gamma+16(FP), R2
	MOVD  blocks+24(FP), R3
	FMOVS inv+32(FP), F31
	VDUP  V31.S[0], V31.S4

rms_loop:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	WORD $0x6E3FDC00 // FMUL V0.4S, V0.4S, V31.4S
	WORD $0x6E3FDC21 // FMUL V1.4S, V1.4S, V31.4S
	WORD $0x6E3FDC42 // FMUL V2.4S, V2.4S, V31.4S
	WORD $0x6E3FDC63 // FMUL V3.4S, V3.4S, V31.4S
	WORD $0x6E24DC00 // FMUL V0.4S, V0.4S, V4.4S
	WORD $0x6E25DC21 // FMUL V1.4S, V1.4S, V5.4S
	WORD $0x6E26DC42 // FMUL V2.4S, V2.4S, V6.4S
	WORD $0x6E27DC63 // FMUL V3.4S, V3.4S, V7.4S
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS $1, R3, R3
	BNE rms_loop
	RET

// func layerNormNormalizeF32BlocksNeon(out, x, gamma, beta *float32, blocks int, mean, inv float32)
TEXT ·layerNormNormalizeF32BlocksNeon(SB), NOSPLIT, $0-48
	MOVD  out+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  gamma+16(FP), R2
	MOVD  beta+24(FP), R3
	MOVD  blocks+32(FP), R4
	FMOVS mean+40(FP), F30
	FMOVS inv+44(FP), F31
	VDUP  V30.S[0], V30.S4
	VDUP  V31.S[0], V31.S4

layer_loop:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R3), [V8.S4, V9.S4, V10.S4, V11.S4]
	WORD $0x4EBED400 // FSUB V0.4S, V0.4S, V30.4S
	WORD $0x4EBED421 // FSUB V1.4S, V1.4S, V30.4S
	WORD $0x4EBED442 // FSUB V2.4S, V2.4S, V30.4S
	WORD $0x4EBED463 // FSUB V3.4S, V3.4S, V30.4S
	WORD $0x6E3FDC00 // FMUL V0.4S, V0.4S, V31.4S
	WORD $0x6E3FDC21 // FMUL V1.4S, V1.4S, V31.4S
	WORD $0x6E3FDC42 // FMUL V2.4S, V2.4S, V31.4S
	WORD $0x6E3FDC63 // FMUL V3.4S, V3.4S, V31.4S
	VFMLA V0.S4, V4.S4, V8.S4
	VFMLA V1.S4, V5.S4, V9.S4
	VFMLA V2.S4, V6.S4, V10.S4
	VFMLA V3.S4, V7.S4, V11.S4
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	SUBS $1, R4, R4
	BNE layer_loop
	RET

// func layerNormGradColumns16Neon(dgamma, dbeta, x, up *float32, mean, inv *float64, rows, width int)
TEXT ·layerNormGradColumns16Neon(SB), NOSPLIT, $0-64
	MOVD dgamma+0(FP), R0
	MOVD dbeta+8(FP), R1
	MOVD x+16(FP), R2
	MOVD up+24(FP), R3
	MOVD mean+32(FP), R4
	MOVD inv+40(FP), R5
	MOVD rows+48(FP), R6
	MOVD width+56(FP), R7
	LSL $2, R7, R7
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

grad_columns_loop:
	// V0–V7 hold dgamma and V8–V15 hold dbeta. Each pair follows
	// ascending row order with separate float64 multiplies and adds.
	FMOVD.P 8(R4), F30
	FMOVD.P 8(R5), F31
	VDUP V30.D[0], V30.D2
	VDUP V31.D[0], V31.D2
	VLD1 (R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1 (R3), [V20.S4, V21.S4, V22.S4, V23.S4]
	WORD $0x0E617A18 // fcvtl v24.2d, v16.2s
	WORD $0x0E617A99 // fcvtl v25.2d, v20.2s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D400 // fadd v0.2d, v0.2d, v24.2d
	WORD $0x4E79D508 // fadd v8.2d, v8.2d, v25.2d
	WORD $0x4E617A18 // fcvtl2 v24.2d, v16.4s
	WORD $0x4E617A99 // fcvtl2 v25.2d, v20.4s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D421 // fadd v1.2d, v1.2d, v24.2d
	WORD $0x4E79D529 // fadd v9.2d, v9.2d, v25.2d
	WORD $0x0E617A38 // fcvtl v24.2d, v17.2s
	WORD $0x0E617AB9 // fcvtl v25.2d, v21.2s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D442 // fadd v2.2d, v2.2d, v24.2d
	WORD $0x4E79D54A // fadd v10.2d, v10.2d, v25.2d
	WORD $0x4E617A38 // fcvtl2 v24.2d, v17.4s
	WORD $0x4E617AB9 // fcvtl2 v25.2d, v21.4s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D463 // fadd v3.2d, v3.2d, v24.2d
	WORD $0x4E79D56B // fadd v11.2d, v11.2d, v25.2d
	WORD $0x0E617A58 // fcvtl v24.2d, v18.2s
	WORD $0x0E617AD9 // fcvtl v25.2d, v22.2s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D484 // fadd v4.2d, v4.2d, v24.2d
	WORD $0x4E79D58C // fadd v12.2d, v12.2d, v25.2d
	WORD $0x4E617A58 // fcvtl2 v24.2d, v18.4s
	WORD $0x4E617AD9 // fcvtl2 v25.2d, v22.4s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D4A5 // fadd v5.2d, v5.2d, v24.2d
	WORD $0x4E79D5AD // fadd v13.2d, v13.2d, v25.2d
	WORD $0x0E617A78 // fcvtl v24.2d, v19.2s
	WORD $0x0E617AF9 // fcvtl v25.2d, v23.2s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D4C6 // fadd v6.2d, v6.2d, v24.2d
	WORD $0x4E79D5CE // fadd v14.2d, v14.2d, v25.2d
	WORD $0x4E617A78 // fcvtl2 v24.2d, v19.4s
	WORD $0x4E617AF9 // fcvtl2 v25.2d, v23.4s
	WORD $0x4EFED718 // fsub v24.2d, v24.2d, v30.2d
	WORD $0x6E7FDF18 // fmul v24.2d, v24.2d, v31.2d
	WORD $0x6E78DF38 // fmul v24.2d, v25.2d, v24.2d
	WORD $0x4E78D4E7 // fadd v7.2d, v7.2d, v24.2d
	WORD $0x4E79D5EF // fadd v15.2d, v15.2d, v25.2d

	ADD R7, R2, R2
	ADD R7, R3, R3
	SUBS $1, R6, R6
	BNE grad_columns_loop
	WORD $0x0E616810 // fcvtn v16.2s, v0.2d
	WORD $0x4E616830 // fcvtn2 v16.4s, v1.2d
	WORD $0x0E616851 // fcvtn v17.2s, v2.2d
	WORD $0x4E616871 // fcvtn2 v17.4s, v3.2d
	WORD $0x0E616892 // fcvtn v18.2s, v4.2d
	WORD $0x4E6168B2 // fcvtn2 v18.4s, v5.2d
	WORD $0x0E6168D3 // fcvtn v19.2s, v6.2d
	WORD $0x4E6168F3 // fcvtn2 v19.4s, v7.2d
	WORD $0x0E616914 // fcvtn v20.2s, v8.2d
	WORD $0x4E616934 // fcvtn2 v20.4s, v9.2d
	WORD $0x0E616955 // fcvtn v21.2s, v10.2d
	WORD $0x4E616975 // fcvtn2 v21.4s, v11.2d
	WORD $0x0E616996 // fcvtn v22.2s, v12.2d
	WORD $0x4E6169B6 // fcvtn2 v22.4s, v13.2d
	WORD $0x0E6169D7 // fcvtn v23.2s, v14.2d
	WORD $0x4E6169F7 // fcvtn2 v23.4s, v15.2d
	VST1 [V16.S4, V17.S4, V18.S4, V19.S4], (R0)
	VST1 [V20.S4, V21.S4, V22.S4, V23.S4], (R1)
	RET
