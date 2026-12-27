#include "textflag.h"

// Four token rows by four output columns. Two features per iteration.
TEXT ·quantShort4x4(SB), NOSPLIT, $0-32
	MOVD input+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD output+16(FP), R2
	MOVD k+24(FP), R3
	LSL $2, R3, R7
	ADD R7, R1, R4
	ADD R7, R4, R5
	ADD R7, R5, R6
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
short_features:
	VLD1.P 64(R0), [V16.D2, V17.D2, V18.D2, V19.D2]
	VLD1.P 8(R1), [V20.S2]
	VFCVTL V20.S2, V20.D2
	VLD1.P 8(R4), [V21.S2]
	VFCVTL V21.S2, V21.D2
	VLD1.P 8(R5), [V22.S2]
	VFCVTL V22.S2, V22.D2
	VLD1.P 8(R6), [V23.S2]
	VFCVTL V23.S2, V23.D2
	WORD $0x4fd41200 // fmla v0.2d, v16.2d, v20.d[0]
	WORD $0x4fd41221 // fmla v1.2d, v17.2d, v20.d[0]
	WORD $0x4fd51202 // fmla v2.2d, v16.2d, v21.d[0]
	WORD $0x4fd51223 // fmla v3.2d, v17.2d, v21.d[0]
	WORD $0x4fd61204 // fmla v4.2d, v16.2d, v22.d[0]
	WORD $0x4fd61225 // fmla v5.2d, v17.2d, v22.d[0]
	WORD $0x4fd71206 // fmla v6.2d, v16.2d, v23.d[0]
	WORD $0x4fd71227 // fmla v7.2d, v17.2d, v23.d[0]
	WORD $0x4fd41a40 // fmla v0.2d, v18.2d, v20.d[1]
	WORD $0x4fd41a61 // fmla v1.2d, v19.2d, v20.d[1]
	WORD $0x4fd51a42 // fmla v2.2d, v18.2d, v21.d[1]
	WORD $0x4fd51a63 // fmla v3.2d, v19.2d, v21.d[1]
	WORD $0x4fd61a44 // fmla v4.2d, v18.2d, v22.d[1]
	WORD $0x4fd61a65 // fmla v5.2d, v19.2d, v22.d[1]
	WORD $0x4fd71a46 // fmla v6.2d, v18.2d, v23.d[1]
	WORD $0x4fd71a67 // fmla v7.2d, v19.2d, v23.d[1]
	SUBS $2, R3, R3
	BNE short_features
	VFCVTN V0.D2, V16.S2
	VFCVTN2 V1.D2, V16.S4
	VST1.P [V16.S4], 16(R2)
	VFCVTN V2.D2, V16.S2
	VFCVTN2 V3.D2, V16.S4
	VST1.P [V16.S4], 16(R2)
	VFCVTN V4.D2, V16.S2
	VFCVTN2 V5.D2, V16.S4
	VST1.P [V16.S4], 16(R2)
	VFCVTN V6.D2, V16.S2
	VFCVTN2 V7.D2, V16.S4
	VST1.P [V16.S4], 16(R2)
	RET
