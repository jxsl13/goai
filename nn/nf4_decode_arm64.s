#include "textflag.h"

// Four FP64 code products rounded to FP32, in codebook order.
#define NF4_SCALE(A, B, D) \
	VFMUL A.D2, V8.D2, V9.D2; \
	VFMUL B.D2, V8.D2, V10.D2; \
	VFCVTN V9.D2, D.S2; \
	VFCVTN2 V10.D2, D.S4

// Select the four bytes of each FP32 result independently, then
// interleave the byte planes on store.
#define NF4_LOOKUP(IDX) \
	VTBL IDX.B16, [V20.B16], V24.B16; \
	VTBL IDX.B16, [V21.B16], V25.B16; \
	VTBL IDX.B16, [V22.B16], V26.B16; \
	VTBL IDX.B16, [V23.B16], V27.B16; \
	VST4.P [V24.B16, V25.B16, V26.B16, V27.B16], 64(R0)

TEXT ·decodeNF4NEON(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD packed+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD codes+24(FP), R3
	MOVD blocks+32(FP), R4
	VLD1.P 64(R3), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1 (R3), [V4.D2, V5.D2, V6.D2, V7.D2]
	VMOVI $15, V11.B16
block:
	VLD1R.P 8(R2), [V8.D2]
	VLD1.P 32(R1), [V28.B16, V29.B16]
	NF4_SCALE(V0, V1, V12)
	NF4_SCALE(V2, V3, V13)
	NF4_SCALE(V4, V5, V14)
	NF4_SCALE(V6, V7, V15)
	// Separate lower and upper halfwords, then even and odd bytes.
	VUZP1 V13.H8, V12.H8, V16.H8
	VUZP2 V13.H8, V12.H8, V17.H8
	VUZP1 V15.H8, V14.H8, V18.H8
	VUZP2 V15.H8, V14.H8, V19.H8
	VUZP1 V18.B16, V16.B16, V20.B16
	VUZP2 V18.B16, V16.B16, V21.B16
	VUZP1 V19.B16, V17.B16, V22.B16
	VUZP2 V19.B16, V17.B16, V23.B16
	// The earlier element occupies the low nibble of each byte.
	VAND V11.B16, V28.B16, V30.B16
	VUSHR $4, V28.B16, V31.B16
	VZIP1 V31.B16, V30.B16, V12.B16
	VZIP2 V31.B16, V30.B16, V13.B16
	VAND V11.B16, V29.B16, V30.B16
	VUSHR $4, V29.B16, V31.B16
	VZIP1 V31.B16, V30.B16, V14.B16
	VZIP2 V31.B16, V30.B16, V15.B16
	NF4_LOOKUP(V12)
	NF4_LOOKUP(V13)
	NF4_LOOKUP(V14)
	NF4_LOOKUP(V15)
	SUBS $1, R4, R4
	BNE block
	RET
