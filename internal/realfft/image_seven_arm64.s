//go:build !purego

#include "textflag.h"

// Rotate four inputs at (S) using roots at (W). The first product
// rounds separately, as in the scalar complex multiplication.
#define ROTATE(S,W,A,B) \
	VLD1 (S), [V14.S4, V15.S4]; \
	VLD1 (W), [V16.S4, V17.S4]; \
	VFMUL V16.S4, V14.S4, A; \
	VFMUL V16.S4, V15.S4, B; \
	VFMLS V17.S4, V15.S4, A; \
	VFMLA V17.S4, V14.S4, B

// Traverse the input streams and their roots from both ends.
#define PAIR(X,Y,P,Q) \
	ROTATE(R7,R9,V18.S4,V19.S4); \
	ROTATE(R8,R10,V20.S4,V21.S4); \
	VFADD V20.S4, V18.S4, X; \
	VFADD V21.S4, V19.S4, Y; \
	VFSUB V20.S4, V18.S4, P; \
	VFSUB V21.S4, V19.S4, Q; \
	ADD R5, R7; \
	SUB R5, R8; \
	ADD R4, R9; \
	SUB R4, R10

// u = a + c1*x + c2*y + c3*z. For v, keep the imaginary and
// negative real parts in V16 and V17 respectively. Separate multiply
// and add instructions match the rounding of speechScale and speechRotate.
#define OUTPUT(C1,C2,C3,S1,S2,S3,OP2,OP3,STORE) \
	VFMUL C1, V2.S4, V14.S4; \
	VFMUL C1, V3.S4, V15.S4; \
	VFMUL S1, V8.S4, V16.S4; \
	VFMUL S1, V9.S4, V17.S4; \
	VFADD V14.S4, V0.S4, V14.S4; \
	VFADD V15.S4, V1.S4, V15.S4; \
	VFMUL C2, V4.S4, V18.S4; \
	VFMUL C2, V5.S4, V19.S4; \
	VFMUL S2, V10.S4, V20.S4; \
	VFMUL S2, V11.S4, V21.S4; \
	VFADD V18.S4, V14.S4, V14.S4; \
	VFADD V19.S4, V15.S4, V15.S4; \
	OP2 V20.S4, V16.S4, V16.S4; \
	OP2 V21.S4, V17.S4, V17.S4; \
	VFMUL C3, V6.S4, V18.S4; \
	VFMUL C3, V7.S4, V19.S4; \
	VFMUL S3, V12.S4, V20.S4; \
	VFMUL S3, V13.S4, V21.S4; \
	VFADD V18.S4, V14.S4, V14.S4; \
	VFADD V19.S4, V15.S4, V15.S4; \
	OP3 V20.S4, V16.S4, V16.S4; \
	OP3 V21.S4, V17.S4, V17.S4; \
	VFADD V17.S4, V14.S4, V18.S4; \
	VFSUB V16.S4, V15.S4, V19.S4; \
	VFSUB V17.S4, V14.S4, V20.S4; \
	VFADD V16.S4, V15.S4, V21.S4; \
	STORE [V18.S4, V19.S4], (R11); \
	STORE [V20.S4, V21.S4], (R12); \
	ADD R4, R11; \
	SUB R4, R12

// Four adjacent radix-seven butterflies. Width is a positive multiple of four.
TEXT ·imageSeven32(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD factors+24(FP), R3
	MOVD width+32(FP), R6
	MOVD stride+40(FP), R5
	LSL $3, R6, R4
	LSL $3, R5
	VLD1R.P 4(R3), [V26.S4]
	VLD1R.P 4(R3), [V27.S4]
	VLD1R.P 4(R3), [V28.S4]
	VLD1R.P 4(R3), [V29.S4]
	VLD1R.P 4(R3), [V30.S4]
	VLD1R (R3), [V31.S4]
	ADD R5<<1, R5, R13
	ADD R4<<2, R4, R14
	ADD R4, R14, R15
loop:
	ADD R5, R1, R7
	ADD R13<<1, R1, R8
	MOVD R2, R9
	ADD R14, R2, R10
	VLD1.P 32(R1), [V0.S4, V1.S4]
	PAIR(V2.S4,V3.S4,V8.S4,V9.S4)
	PAIR(V4.S4,V5.S4,V10.S4,V11.S4)
	PAIR(V6.S4,V7.S4,V12.S4,V13.S4)
	VFADD V2.S4, V0.S4, V14.S4
	VFADD V3.S4, V1.S4, V15.S4
	VFADD V4.S4, V14.S4, V14.S4
	VFADD V5.S4, V15.S4, V15.S4
	VFADD V6.S4, V14.S4, V14.S4
	VFADD V7.S4, V15.S4, V15.S4
	ADD R4, R0, R11
	ADD R15, R0, R12
	// Only the last pass interleaves real and imaginary values.
	CMP R4, R5
	BNE packed
	VST2.P [V14.S4, V15.S4], 32(R0)
	OUTPUT(V26.S4,V27.S4,V28.S4,V29.S4,V30.S4,V31.S4,VFADD,VFADD,VST2)
	OUTPUT(V27.S4,V28.S4,V26.S4,V30.S4,V31.S4,V29.S4,VFSUB,VFSUB,VST2)
	OUTPUT(V28.S4,V26.S4,V27.S4,V31.S4,V29.S4,V30.S4,VFSUB,VFADD,VST2)
	B next
packed:
	VST1.P [V14.S4, V15.S4], 32(R0)
	OUTPUT(V26.S4,V27.S4,V28.S4,V29.S4,V30.S4,V31.S4,VFADD,VFADD,VST1)
	OUTPUT(V27.S4,V28.S4,V26.S4,V30.S4,V31.S4,V29.S4,VFSUB,VFSUB,VST1)
	OUTPUT(V28.S4,V26.S4,V27.S4,V31.S4,V29.S4,V30.S4,VFSUB,VFADD,VST1)
next:
	ADD $32, R2
	SUBS $4, R6
	BNE loop
	RET
