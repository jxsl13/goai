//go:build !purego

#include "textflag.h"

// Rotate the two inputs at (S) using roots at (W). The first product
// rounds separately, as in the scalar complex multiplication.
#define ROTATE(S,W,A,B) \
	VLD2 (S), [V14.D2, V15.D2]; \
	VLD2 (W), [V16.D2, V17.D2]; \
	VFMUL V16.D2, V14.D2, A; \
	VFMUL V16.D2, V15.D2, B; \
	VFMLS V17.D2, V15.D2, A; \
	VFMLA V17.D2, V14.D2, B

// Traverse the input streams and their roots from both ends.
#define PAIR(X,Y,P,Q) \
	ROTATE(R7,R9,V18.D2,V19.D2); \
	ROTATE(R8,R10,V20.D2,V21.D2); \
	VFADD V20.D2, V18.D2, X; \
	VFADD V21.D2, V19.D2, Y; \
	VFSUB V20.D2, V18.D2, P; \
	VFSUB V21.D2, V19.D2, Q; \
	ADD R5, R7; \
	SUB R5, R8; \
	ADD R4, R9; \
	SUB R4, R10

// u = a + c1*x + c2*y + c3*z. For v, keep the imaginary and
// negative real parts in V16 and V17 respectively. Separate multiply
// and add instructions match the rounding of speechScale and speechRotate.
#define OUTPUT(C1,C2,C3,S1,S2,S3,OP2,OP3) \
	VFMUL C1, V2.D2, V14.D2; \
	VFMUL C1, V3.D2, V15.D2; \
	VFMUL S1, V8.D2, V16.D2; \
	VFMUL S1, V9.D2, V17.D2; \
	VFADD V14.D2, V0.D2, V14.D2; \
	VFADD V15.D2, V1.D2, V15.D2; \
	VFMUL C2, V4.D2, V18.D2; \
	VFMUL C2, V5.D2, V19.D2; \
	VFMUL S2, V10.D2, V20.D2; \
	VFMUL S2, V11.D2, V21.D2; \
	VFADD V18.D2, V14.D2, V14.D2; \
	VFADD V19.D2, V15.D2, V15.D2; \
	OP2 V20.D2, V16.D2, V16.D2; \
	OP2 V21.D2, V17.D2, V17.D2; \
	VFMUL C3, V6.D2, V18.D2; \
	VFMUL C3, V7.D2, V19.D2; \
	VFMUL S3, V12.D2, V20.D2; \
	VFMUL S3, V13.D2, V21.D2; \
	VFADD V18.D2, V14.D2, V14.D2; \
	VFADD V19.D2, V15.D2, V15.D2; \
	OP3 V20.D2, V16.D2, V16.D2; \
	OP3 V21.D2, V17.D2, V17.D2; \
	VFADD V17.D2, V14.D2, V18.D2; \
	VFSUB V16.D2, V15.D2, V19.D2; \
	VFSUB V17.D2, V14.D2, V20.D2; \
	VFADD V16.D2, V15.D2, V21.D2; \
	VST2 [V18.D2, V19.D2], (R11); \
	VST2 [V20.D2, V21.D2], (R12); \
	ADD R4, R11; \
	SUB R4, R12

// Two adjacent radix-seven butterflies per iteration, width positive and even.
TEXT ·sevenPairs(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD roots+16(FP), R2
	MOVD factors+24(FP), R3
	MOVD width+32(FP), R6
	MOVD stride+40(FP), R5
	LSL $4, R6, R4
	LSL $4, R5
	VLD1R.P 8(R3), [V26.D2]
	VLD1R.P 8(R3), [V27.D2]
	VLD1R.P 8(R3), [V28.D2]
	VLD1R.P 8(R3), [V29.D2]
	VLD1R.P 8(R3), [V30.D2]
	VLD1R (R3), [V31.D2]
	ADD R5<<1, R5, R13
	ADD R4<<2, R4, R14
	ADD R4, R14, R15
loop:
	ADD R5, R1, R7
	ADD R13<<1, R1, R8
	MOVD R2, R9
	ADD R14, R2, R10
	VLD2.P 32(R1), [V0.D2, V1.D2]
	PAIR(V2.D2,V3.D2,V8.D2,V9.D2)
	PAIR(V4.D2,V5.D2,V10.D2,V11.D2)
	PAIR(V6.D2,V7.D2,V12.D2,V13.D2)
	VFADD V2.D2, V0.D2, V14.D2
	VFADD V3.D2, V1.D2, V15.D2
	VFADD V4.D2, V14.D2, V14.D2
	VFADD V5.D2, V15.D2, V15.D2
	VFADD V6.D2, V14.D2, V14.D2
	VFADD V7.D2, V15.D2, V15.D2
	ADD R4, R0, R11
	ADD R15, R0, R12
	VST2.P [V14.D2, V15.D2], 32(R0)
	OUTPUT(V26.D2,V27.D2,V28.D2,V29.D2,V30.D2,V31.D2,VFADD,VFADD)
	OUTPUT(V27.D2,V28.D2,V26.D2,V30.D2,V31.D2,V29.D2,VFSUB,VFSUB)
	OUTPUT(V28.D2,V26.D2,V27.D2,V31.D2,V29.D2,V30.D2,VFSUB,VFADD)
	ADD $32, R2
	SUBS $2, R6
	BNE loop
	RET
