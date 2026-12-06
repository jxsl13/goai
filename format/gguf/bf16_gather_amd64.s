#include "textflag.h"

TEXT ·haveRawBF16Gather(SB), NOSPLIT, $0-1
	XORL AX, AX
	CPUID
	CMPL AX, $7
	JB noRawBF16Gather
	// The gather path is qualified on Intel. The CPU vendor string is
	// returned as EBX, EDX, ECX by CPUID leaf zero.
	CMPL BX, $0x756e6547
	JNE noRawBF16Gather
	CMPL DX, $0x49656e69
	JNE noRawBF16Gather
	CMPL CX, $0x6c65746e
	JNE noRawBF16Gather
	MOVL $1, AX
	CPUID
	ANDL $0x18000000, CX
	CMPL CX, $0x18000000
	JNE noRawBF16Gather
	XORL CX, CX
	XGETBV
	ANDL $0xe6, AX
	CMPL AX, $0xe6
	JNE noRawBF16Gather
	MOVL $7, AX
	XORL CX, CX
	CPUID
	ANDL $0xc0010020, BX
	CMPL BX, $0xc0010020
	JNE noRawBF16Gather
	// Limit the policy to the newer Xeon class tested for gather throughput.
	// The kernel itself does not use a BF16 arithmetic instruction.
	CMPL AX, $1
	JB noRawBF16Gather
	MOVL $7, AX
	MOVL $1, CX
	CPUID
	TESTL $0x20, AX
	JE noRawBF16Gather
	MOVB $1, ret+0(FP)
	RET
noRawBF16Gather:
	MOVB $0, ret+0(FP)
	RET


DATA ·rawBF16GatherRows+0(SB)/8, $0x0706050403020100
DATA ·rawBF16GatherRows+8(SB)/8, $0
GLOBL ·rawBF16GatherRows(SB), RODATA|NOPTR, $16

TEXT ·rawBF16GatherTile(SB), NOSPLIT, $0-32
	MOVQ input+0(FP), AX
	MOVQ weights+8(FP), BX
	MOVQ output+16(FP), CX
	MOVQ k+24(FP), DX
	LEAQ (DX)(DX*1), R8
	MOVD R8, X10
	VPBROADCASTD X10, Y10
	VPMOVZXBD ·rawBF16GatherRows(SB), Y9
	VPMULLD Y10, Y9, Y9
	MOVL $255, R9
	VXORPD Z0, Z0, Z0
	DECQ DX
gatherFeatures:
	KMOVW R9, K1
	VPGATHERDD (BX)(Y9*1), K1, Y8
	VPSLLD $16, Y8, Y8
	VCVTPS2PD Y8, Z8
	VFMADD231PD.BCST (AX), Z8, Z0
	ADDQ $2, BX
	ADDQ $8, AX
	DECQ DX
	JNE gatherFeatures

	// Load the final feature from the high halfword without crossing a row.
	KMOVW R9, K1
	VPGATHERDD -2(BX)(Y9*1), K1, Y8
	VPSRLD $16, Y8, Y8
	VPSLLD $16, Y8, Y8
	VCVTPS2PD Y8, Z8
	VFMADD231PD.BCST (AX), Z8, Z0
	VCVTPD2PS Z0, Y8
	VMOVUPS Y8, (CX)
	VZEROUPPER
	RET
