#include "textflag.h"

// Split high and low halfwords. Round up when low > 0x8000, or
// low == 0x8000 and high is odd. Subtracting a true mask adds one.
// Compare the full magnitude before rounding to preserve NaN payloads.
#define ROUND8(X,Y,OUT) \
	VSHL $1, X.S4, V8.S4; \
	VSHL $1, Y.S4, V9.S4; \
	VUZP1 Y.H8, X.H8, V4.H8; \
	VUZP2 Y.H8, X.H8, V5.H8; \
	VCMHI V16.S4, V8.S4, V8.S4; \
	VCMHI V16.S4, V9.S4, V9.S4; \
	VAND V17.B16, V5.B16, V6.B16; \
	VSUB V6.H8, V18.H8, V6.H8; \
	VUZP2 V9.H8, V8.H8, OUT.H8; \
	VCMHI V6.H8, V4.H8, V6.H8; \
	VORR V19.B16, V5.B16, V7.B16; \
	VSUB V6.H8, V5.H8, V6.H8; \
	VBSL V6.B16, V7.B16, OUT.B16

TEXT ·narrowBF16Blocks(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD count+16(FP), R2
	MOVD $0xff000000, R3
	VDUP R3, V16.S4
	MOVD $1, R3
	VDUP R3, V17.H8
	MOVD $0x8000, R3
	VDUP R3, V18.H8
	MOVD $0x0040, R3
	VDUP R3, V19.H8
loop:
	VLD1.P 64(R1), [V0.S4,V1.S4,V2.S4,V3.S4]
	ROUND8(V0,V1,V10)
	ROUND8(V2,V3,V11)
	VST1.P [V10.H8,V11.H8], 32(R0)
	SUBS $16, R2
	BNE loop
	RET
