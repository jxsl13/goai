//go:build !goexperiment.simd

#include "textflag.h"

// Four output rows by eight columns. One FP64 pair per accumulator.
// FMLA Vd.2D, Vb.2D, Va.D[lane]
#define HEAD_FMA(d,b,a,lane) WORD $(0x4fc01000 | (a)<<16 | (b)<<5 | (d) | (lane)<<11)
#define HEAD_ROW(d,a,lane) \
	HEAD_FMA(d,18,a,lane); \
	HEAD_FMA(d+1,19,a,lane); \
	HEAD_FMA(d+2,20,a,lane); \
	HEAD_FMA(d+3,21,a,lane)
#define HEAD_STORE(a,b,c,d,ptr) \
	VFCVTN a.D2, V22.S2; \
	VFCVTN2 b.D2, V22.S4; \
	VFCVTN c.D2, V23.S2; \
	VFCVTN2 d.D2, V23.S4; \
	VST1.P [V22.S4, V23.S4], 32(ptr)

TEXT ·headGradientRows(SB), NOSPLIT, $0-64
	MOVD x+0(FP), R0
	MOVD y+8(FP), R1
	MOVD z+16(FP), R2
	MOVD groups+24(FP), R3
	MOVD k+32(FP), R4
	MOVD n+40(FP), R5
	MOVD lda+48(FP), R6
	MOVD ldb+56(FP), R7
	LSL $2, R5, R5
	LSL $2, R6, R6
	LSL $2, R7, R7
rows:
	ADD R5, R2, R8
	ADD R5, R8, R9
	ADD R5, R9, R10
	MOVD R1, R11
	MOVD R5, R12
cols:
	MOVD R0, R13
	MOVD R11, R14
	MOVD R4, R15
	VMOVI $0, V0.B16
	VMOVI $0, V1.B16
	VMOVI $0, V2.B16
	VMOVI $0, V3.B16
	VMOVI $0, V4.B16
	VMOVI $0, V5.B16
	VMOVI $0, V6.B16
	VMOVI $0, V7.B16
	VMOVI $0, V8.B16
	VMOVI $0, V9.B16
	VMOVI $0, V10.B16
	VMOVI $0, V11.B16
	VMOVI $0, V12.B16
	VMOVI $0, V13.B16
	VMOVI $0, V14.B16
	VMOVI $0, V15.B16
features:
	VLD1 (R13), [V22.S4]
	VLD1 (R14), [V23.S4, V24.S4]
	ADD R6, R13, R13
	ADD R7, R14, R14
	VFCVTL V22.S2, V16.D2
	VFCVTL2 V22.S4, V17.D2
	VFCVTL V23.S2, V18.D2
	VFCVTL2 V23.S4, V19.D2
	VFCVTL V24.S2, V20.D2
	VFCVTL2 V24.S4, V21.D2
	HEAD_ROW(0,16,0)
	HEAD_ROW(4,16,1)
	HEAD_ROW(8,17,0)
	HEAD_ROW(12,17,1)
	SUBS $1, R15, R15
	BNE features
	HEAD_STORE(V0,V1,V2,V3,R2)
	HEAD_STORE(V4,V5,V6,V7,R8)
	HEAD_STORE(V8,V9,V10,V11,R9)
	HEAD_STORE(V12,V13,V14,V15,R10)
	ADD $32, R11, R11
	SUBS $32, R12, R12
	BNE cols
	MOVD R10, R2
	ADD $16, R0, R0
	SUBS $1, R3, R3
	BNE rows
	RET
