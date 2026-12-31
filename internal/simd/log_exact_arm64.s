// Based on math/log.go from the Go standard library.
// Copyright 2009 The Go Authors. All rights reserved. See LICENSE-Go.
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.

#include "textflag.h"

DATA logExactConstants<>+0(SB)/8, $0x3fe62e42fee00000
DATA logExactConstants<>+8(SB)/8, $0x3fe62e42fee00000
DATA logExactConstants<>+16(SB)/8, $0x3dea39ef35793c76
DATA logExactConstants<>+24(SB)/8, $0x3dea39ef35793c76
DATA logExactConstants<>+32(SB)/8, $0x3fe5555555555593
DATA logExactConstants<>+40(SB)/8, $0x3fe5555555555593
DATA logExactConstants<>+48(SB)/8, $0x3fd999999997fa04
DATA logExactConstants<>+56(SB)/8, $0x3fd999999997fa04
DATA logExactConstants<>+64(SB)/8, $0x3fd2492494229359
DATA logExactConstants<>+72(SB)/8, $0x3fd2492494229359
DATA logExactConstants<>+80(SB)/8, $0x3fcc71c51d8e78af
DATA logExactConstants<>+88(SB)/8, $0x3fcc71c51d8e78af
DATA logExactConstants<>+96(SB)/8, $0x3fc7466496cb03de
DATA logExactConstants<>+104(SB)/8, $0x3fc7466496cb03de
DATA logExactConstants<>+112(SB)/8, $0x3fc39a09d078c69f
DATA logExactConstants<>+120(SB)/8, $0x3fc39a09d078c69f
DATA logExactConstants<>+128(SB)/8, $0x3fc2f112df3e5244
DATA logExactConstants<>+136(SB)/8, $0x3fc2f112df3e5244
DATA logExactConstants<>+144(SB)/8, $0x3ff0000000000000
DATA logExactConstants<>+152(SB)/8, $0x3ff0000000000000
DATA logExactConstants<>+160(SB)/8, $0x4000000000000000
DATA logExactConstants<>+168(SB)/8, $0x4000000000000000
DATA logExactConstants<>+176(SB)/8, $0x3fe0000000000000
DATA logExactConstants<>+184(SB)/8, $0x3fe0000000000000
DATA logExactConstants<>+192(SB)/8, $0x0010000000000000
DATA logExactConstants<>+200(SB)/8, $0x0010000000000000
DATA logExactConstants<>+208(SB)/8, $0x7fe0000000000000
DATA logExactConstants<>+216(SB)/8, $0x7fe0000000000000
DATA logExactConstants<>+224(SB)/8, $0x3fe6a09e667f3bcd
DATA logExactConstants<>+232(SB)/8, $0x3fe6a09e667f3bcd
GLOBL logExactConstants<>(SB), RODATA|NOPTR, $240

// V16–17 hold the split ln(2), V18–24 the seven polynomial coefficients.
// After widening, require both lanes to be positive normal FP64 values.
// Subtract the bit pattern of sqrt(2)/2 before extracting the signed
// exponent so the mantissa lands in [sqrt(2)/2, sqrt(2)). Match the
// fused multiply-add order of Go's ARM64 math.log, including hfsq + R.
#define LOG_PAIRS(LOAD, STORE) \
	MOVD $logExactConstants<>(SB), R3; \
	VLD1.P 64(R3), [V16.D2, V17.D2, V18.D2, V19.D2]; \
	VLD1.P 64(R3), [V20.D2, V21.D2, V22.D2, V23.D2]; \
	VLD1.P 64(R3), [V24.D2, V25.D2, V26.D2, V27.D2]; \
	VLD1 (R3), [V28.D2, V29.D2, V30.D2]; \
	MOVD ZR, R4; \
	pair: \
	LOAD; \
	VSUB V28.D2, V0.D2, V13.D2; \
	VCMHI V13.D2, V29.D2, V13.D2; \
	WORD $0x6e31a9ad; /* UMINV B13, V13.16B */ \
	VMOV V13.B[0], R5; \
	CBZ R5, done; \
	VSUB V30.D2, V0.D2, V1.D2; \
	VSSHR $52, V1.D2, V1.D2; \
	VSHL $52, V1.D2, V2.D2; \
	VSUB V2.D2, V0.D2, V0.D2; \
	VSCVTF V1.D2, V1.D2; \
	VFSUB V25.D2, V0.D2, V0.D2; \
	VFADD V26.D2, V0.D2, V2.D2; \
	VFDIV V2.D2, V0.D2, V2.D2; \
	VFMUL V2.D2, V2.D2, V3.D2; \
	VFMUL V3.D2, V3.D2, V4.D2; \
	VMOV V22.B16, V5.B16; \
	VMOV V21.B16, V6.B16; \
	VFMLA V24.D2, V4.D2, V5.D2; \
	VFMLA V23.D2, V4.D2, V6.D2; \
	VMOV V20.B16, V7.B16; \
	VMOV V19.B16, V8.B16; \
	VFMLA V5.D2, V4.D2, V7.D2; \
	VFMLA V6.D2, V4.D2, V8.D2; \
	VMOV V18.B16, V9.B16; \
	VFMLA V7.D2, V4.D2, V9.D2; \
	VFMUL V4.D2, V8.D2, V8.D2; \
	VFMLA V3.D2, V9.D2, V8.D2; \
	VFMUL V27.D2, V0.D2, V10.D2; \
	VFMLA V10.D2, V0.D2, V8.D2; \
	VFMUL V17.D2, V1.D2, V11.D2; \
	VFMLA V2.D2, V8.D2, V11.D2; \
	VFNEG V11.D2, V11.D2; \
	VFMLA V10.D2, V0.D2, V11.D2; \
	VFSUB V0.D2, V11.D2, V11.D2; \
	VFMUL V16.D2, V1.D2, V12.D2; \
	VFSUB V11.D2, V12.D2, V12.D2; \
	STORE; \
	ADD $2, R4, R4; \
	CMP R2, R4; \
	BLT pair; \
	done: \
	MOVD R4, done+24(FP); \
	RET

#define LOAD32 VLD1.P 8(R1), [V0.S2]; VFCVTL V0.S2, V0.D2
#define STORE32 VFCVTN V12.D2, V12.S2; VST1.P [V12.S2], 8(R0)
#define LOAD64 VLD1.P 16(R1), [V0.D2]
#define STORE64 VST1.P [V12.D2], 16(R0)

TEXT ·logExactF32NEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	LOG_PAIRS(LOAD32, STORE32)

TEXT ·logExactF64NEON(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD n+16(FP), R2
	LOG_PAIRS(LOAD64, STORE64)
