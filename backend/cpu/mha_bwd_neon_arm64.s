//go:build !goexperiment.simd

#include "textflag.h"

#define MHA_WIDEN4(SRC, LO, HI) \
	VLD1.P 16(SRC), [V0.S4]; \
	VFCVTL V0.S2, LO.D2; \
	VFCVTL2 V0.S4, HI.D2

#define MHA_LOAD_F64_4(SRC, LO, HI) VLD1.P 32(SRC), [LO.D2, HI.D2]

#define MHA_ACCUMULATE4(DST, LO, HI, WEIGHT) \
	VLD1 (DST), [V12.D2, V13.D2]; \
	VFMLA WEIGHT.D2, LO.D2, V12.D2; \
	VFMLA WEIGHT.D2, HI.D2, V13.D2; \
	VST1.P [V12.D2, V13.D2], 32(DST)

#define MHA_KEY_UPDATE(LOAD, KEY, DST, WEIGHT) \
	LOAD(KEY, V4, V5); \
	VFMLA WEIGHT.D2, V4.D2, V28.D2; \
	VFMLA WEIGHT.D2, V5.D2, V29.D2; \
	MHA_ACCUMULATE4(DST, V14, V15, WEIGHT)

#define MHA_SCORE_UPDATE(KEY, LO, HI) \
	MHA_WIDEN4(KEY, V4, V5); \
	VFMLA V12.D2, V4.D2, LO.D2; \
	VFMLA V13.D2, V5.D2, HI.D2

// Four keys at a time, keeping each feature's accumulation order.
TEXT ·mhaKeys4F32NEON(SB), NOSPLIT, $0-80
	MOVD k+0(FP), R0
	MOVD q+8(FP), R1
	MOVD dq+16(FP), R2
	MOVD dkAcc+24(FP), R3
	MOVD dk+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $2, R5, R5
	LSL $3, R4, R6
	ADD R5, R0, R7
	ADD R5, R7, R8
	ADD R5, R8, R9
	ADD R6, R3, R10
	ADD R6, R10, R11
	ADD R6, R11, R12
	FMOVD d0+48(FP), F24
	VDUP V24.D[0], V24.D2
	FMOVD d1+56(FP), F25
	VDUP V25.D[0], V25.D2
	FMOVD d2+64(FP), F26
	VDUP V26.D[0], V26.D2
	FMOVD d3+72(FP), F27
	VDUP V27.D[0], V27.D2
key_loop:
	MHA_WIDEN4(R1, V14, V15)
	VLD1 (R2), [V28.D2, V29.D2]
	MHA_KEY_UPDATE(MHA_WIDEN4, R0, R3, V24)
	MHA_KEY_UPDATE(MHA_WIDEN4, R7, R10, V25)
	MHA_KEY_UPDATE(MHA_WIDEN4, R8, R11, V26)
	MHA_KEY_UPDATE(MHA_WIDEN4, R9, R12, V27)
	VST1.P [V28.D2, V29.D2], 32(R2)
	SUBS $4, R4
	BNE key_loop
	RET

// Accumulate dV per feature and dA per key. A dA lane sees each feature
// in ascending order, with the same fused multiply-add as the scalar loop.
TEXT ·mhaValues4F32NEON(SB), NOSPLIT, $0-80
	MOVD v+0(FP), R0
	MOVD grad+8(FP), R1
	MOVD dv+16(FP), R2
	MOVD dA+24(FP), R3
	MOVD dk+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $2, R5, R5
	LSL $3, R4, R6
	ADD R5, R0, R7
	ADD R5, R7, R8
	ADD R5, R8, R9
	ADD R6, R2, R10
	ADD R6, R10, R11
	ADD R6, R11, R12
	FMOVD a0+48(FP), F24
	VDUP V24.D[0], V24.D2
	FMOVD a1+56(FP), F25
	VDUP V25.D[0], V25.D2
	FMOVD a2+64(FP), F26
	VDUP V26.D[0], V26.D2
	FMOVD a3+72(FP), F27
	VDUP V27.D[0], V27.D2
	VMOVI $0, V28.B16
	VMOVI $0, V29.B16
value_loop:
	MHA_WIDEN4(R1, V14, V15)
	MHA_WIDEN4(R0, V4, V5)
	MHA_ACCUMULATE4(R2, V14, V15, V24)
	MHA_WIDEN4(R7, V6, V7)
	MHA_ACCUMULATE4(R10, V14, V15, V25)
	MHA_WIDEN4(R8, V8, V9)
	MHA_ACCUMULATE4(R11, V14, V15, V26)
	MHA_WIDEN4(R9, V10, V11)
	MHA_ACCUMULATE4(R12, V14, V15, V27)

	// Bring the same feature from each key into adjacent lanes. Each
	// accumulator receives the four features in their original order.
	VZIP1 V6.D2, V4.D2, V16.D2
	VZIP2 V6.D2, V4.D2, V17.D2
	WORD $0x4fce121c // FMLA V28.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3c // FMLA V28.2D, V17.2D, V14.D[1]
	VZIP1 V10.D2, V8.D2, V16.D2
	VZIP2 V10.D2, V8.D2, V17.D2
	WORD $0x4fce121d // FMLA V29.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3d // FMLA V29.2D, V17.2D, V14.D[1]
	VZIP1 V7.D2, V5.D2, V16.D2
	VZIP2 V7.D2, V5.D2, V17.D2
	WORD $0x4fcf121c // FMLA V28.2D, V16.2D, V15.D[0]
	WORD $0x4fcf1a3c // FMLA V28.2D, V17.2D, V15.D[1]
	VZIP1 V11.D2, V9.D2, V16.D2
	VZIP2 V11.D2, V9.D2, V17.D2
	WORD $0x4fcf121d // FMLA V29.2D, V16.2D, V15.D[0]
	WORD $0x4fcf1a3d // FMLA V29.2D, V17.2D, V15.D[1]
	SUBS $4, R4
	BNE value_loop
	VST1 [V28.D2, V29.D2], (R3)
	RET


// Compute groups of four scores with the four independent dot4 lanes.
TEXT ·mhaScoresF32NEON(SB), NOSPLIT, $0-48
	MOVD q+0(FP), R0
	MOVD k+8(FP), R1
	MOVD scores+16(FP), R2
	MOVD dk+24(FP), R3
	MOVD stride+32(FP), R4
	MOVD count+40(FP), R5
	LSL $2, R4, R4

score_group:
	MOVD R0, R6
	MOVD R1, R7
	ADD R4, R7, R8
	ADD R4, R8, R9
	ADD R4, R9, R10
	ADD R4, R10, R1
	MOVD R3, R11
	VMOVI $0, V16.B16
	VMOVI $0, V17.B16
	VMOVI $0, V18.B16
	VMOVI $0, V19.B16
	VMOVI $0, V20.B16
	VMOVI $0, V21.B16
	VMOVI $0, V22.B16
	VMOVI $0, V23.B16

score_features:
	MHA_WIDEN4(R6, V12, V13)
	MHA_SCORE_UPDATE(R7, V16, V17)
	MHA_SCORE_UPDATE(R8, V18, V19)
	MHA_SCORE_UPDATE(R9, V20, V21)
	MHA_SCORE_UPDATE(R10, V22, V23)
	SUBS $4, R11
	BNE score_features

	WORD $0x6E71D600 // FADDP V0.2D, V16.2D, V17.2D
	WORD $0x6E73D641 // FADDP V1.2D, V18.2D, V19.2D
	WORD $0x6E75D682 // FADDP V2.2D, V20.2D, V21.2D
	WORD $0x6E77D6C3 // FADDP V3.2D, V22.2D, V23.2D
	WORD $0x6E61D400 // FADDP V0.2D, V0.2D, V1.2D
	WORD $0x6E63D442 // FADDP V2.2D, V2.2D, V3.2D
	VST1.P [V0.D2], 16(R2)
	VST1.P [V2.D2], 16(R2)
	SUBS $4, R5
	BNE score_group
	RET

// Four keys at a time, keeping each feature's accumulation order.
TEXT ·mhaKeys4F64NEON(SB), NOSPLIT, $0-80
	MOVD k+0(FP), R0
	MOVD q+8(FP), R1
	MOVD dq+16(FP), R2
	MOVD dkAcc+24(FP), R3
	MOVD dk+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $3, R5, R5
	LSL $3, R4, R6
	ADD R5, R0, R7
	ADD R5, R7, R8
	ADD R5, R8, R9
	ADD R6, R3, R10
	ADD R6, R10, R11
	ADD R6, R11, R12
	FMOVD d0+48(FP), F24
	VDUP V24.D[0], V24.D2
	FMOVD d1+56(FP), F25
	VDUP V25.D[0], V25.D2
	FMOVD d2+64(FP), F26
	VDUP V26.D[0], V26.D2
	FMOVD d3+72(FP), F27
	VDUP V27.D[0], V27.D2
key_loop:
	MHA_LOAD_F64_4(R1, V14, V15)
	VLD1 (R2), [V28.D2, V29.D2]
	MHA_KEY_UPDATE(MHA_LOAD_F64_4, R0, R3, V24)
	MHA_KEY_UPDATE(MHA_LOAD_F64_4, R7, R10, V25)
	MHA_KEY_UPDATE(MHA_LOAD_F64_4, R8, R11, V26)
	MHA_KEY_UPDATE(MHA_LOAD_F64_4, R9, R12, V27)
	VST1.P [V28.D2, V29.D2], 32(R2)
	SUBS $4, R4
	BNE key_loop
	RET

// Accumulate dV per feature and dA per key. A dA lane sees each feature
// in ascending order, with the same fused multiply-add as the scalar loop.
TEXT ·mhaValues4F64NEON(SB), NOSPLIT, $0-80
	MOVD v+0(FP), R0
	MOVD grad+8(FP), R1
	MOVD dv+16(FP), R2
	MOVD dA+24(FP), R3
	MOVD dk+32(FP), R4
	MOVD stride+40(FP), R5
	LSL $3, R5, R5
	LSL $3, R4, R6
	ADD R5, R0, R7
	ADD R5, R7, R8
	ADD R5, R8, R9
	ADD R6, R2, R10
	ADD R6, R10, R11
	ADD R6, R11, R12
	FMOVD a0+48(FP), F24
	VDUP V24.D[0], V24.D2
	FMOVD a1+56(FP), F25
	VDUP V25.D[0], V25.D2
	FMOVD a2+64(FP), F26
	VDUP V26.D[0], V26.D2
	FMOVD a3+72(FP), F27
	VDUP V27.D[0], V27.D2
	VMOVI $0, V28.B16
	VMOVI $0, V29.B16
value_loop:
	MHA_LOAD_F64_4(R1, V14, V15)
	MHA_LOAD_F64_4(R0, V4, V5)
	MHA_ACCUMULATE4(R2, V14, V15, V24)
	MHA_LOAD_F64_4(R7, V6, V7)
	MHA_ACCUMULATE4(R10, V14, V15, V25)
	MHA_LOAD_F64_4(R8, V8, V9)
	MHA_ACCUMULATE4(R11, V14, V15, V26)
	MHA_LOAD_F64_4(R9, V10, V11)
	MHA_ACCUMULATE4(R12, V14, V15, V27)

	// Bring the same feature from each key into adjacent lanes. Each
	// accumulator receives the four features in their original order.
	VZIP1 V6.D2, V4.D2, V16.D2
	VZIP2 V6.D2, V4.D2, V17.D2
	WORD $0x4fce121c // FMLA V28.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3c // FMLA V28.2D, V17.2D, V14.D[1]
	VZIP1 V10.D2, V8.D2, V16.D2
	VZIP2 V10.D2, V8.D2, V17.D2
	WORD $0x4fce121d // FMLA V29.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3d // FMLA V29.2D, V17.2D, V14.D[1]
	VZIP1 V7.D2, V5.D2, V16.D2
	VZIP2 V7.D2, V5.D2, V17.D2
	WORD $0x4fcf121c // FMLA V28.2D, V16.2D, V15.D[0]
	WORD $0x4fcf1a3c // FMLA V28.2D, V17.2D, V15.D[1]
	VZIP1 V11.D2, V9.D2, V16.D2
	VZIP2 V11.D2, V9.D2, V17.D2
	WORD $0x4fcf121d // FMLA V29.2D, V16.2D, V15.D[0]
	WORD $0x4fcf1a3d // FMLA V29.2D, V17.2D, V15.D[1]
	SUBS $4, R4
	BNE value_loop
	VST1 [V28.D2, V29.D2], (R3)
	RET

// Each lane is a separate key; features enter its sum in ascending order.
TEXT ·mhaScoresF64NEON(SB), NOSPLIT, $0-48
	MOVD q+0(FP), R0
	MOVD k+8(FP), R1
	MOVD scores+16(FP), R2
	MOVD dk+24(FP), R3
	MOVD stride+32(FP), R4
	MOVD count+40(FP), R5
	LSL $3, R4, R4

score_group:
	MOVD R0, R6
	MOVD R1, R7
	ADD R4, R7, R8
	ADD R4, R8, R9
	ADD R4, R9, R10
	ADD R4, R10, R1
	MOVD R3, R11
	VMOVI $0, V28.B16
	VMOVI $0, V29.B16

score_features:
	VLD1.P 16(R6), [V14.D2]
	VLD1.P 16(R7), [V4.D2]
	VLD1.P 16(R8), [V6.D2]
	VLD1.P 16(R9), [V8.D2]
	VLD1.P 16(R10), [V10.D2]
	VZIP1 V6.D2, V4.D2, V16.D2
	VZIP2 V6.D2, V4.D2, V17.D2
	WORD $0x4fce121c // FMLA V28.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3c // FMLA V28.2D, V17.2D, V14.D[1]
	VZIP1 V10.D2, V8.D2, V16.D2
	VZIP2 V10.D2, V8.D2, V17.D2
	WORD $0x4fce121d // FMLA V29.2D, V16.2D, V14.D[0]
	WORD $0x4fce1a3d // FMLA V29.2D, V17.2D, V14.D[1]
	SUBS $2, R11
	BNE score_features
	VST1.P [V28.D2, V29.D2], 32(R2)
	SUBS $4, R5
	BNE score_group
	RET

#define MHA_PAIR_SCORE(KEY, A0, A1, B0, B1) \
    MHA_WIDEN4(KEY, V4, V5); \
    VFMLA V24.D2, V4.D2, A0.D2; \
    VFMLA V25.D2, V5.D2, A1.D2; \
    VFMLA V26.D2, V4.D2, B0.D2; \
    VFMLA V27.D2, V5.D2, B1.D2

// Reduce each key's dot4 lanes as (a+b)+(c+d).
#define MHA_PAIR_SCORE_STORE(A,B,C,D,E,F,G,H,DST) \
    WORD $(0x6e60d400 | B<<16 | A<<5 | 0); \
    WORD $(0x6e60d400 | D<<16 | C<<5 | 1); \
    WORD $(0x6e60d400 | F<<16 | E<<5 | 2); \
    WORD $(0x6e60d400 | H<<16 | G<<5 | 3); \
    WORD $0x6e61d400; \
    WORD $0x6e63d442; \
    VST1.P [V0.D2], 16(DST); \
    VST1.P [V2.D2], 16(DST)

// Score two query heads over the same four keys per pass.
TEXT ·mhaScoresPairF32NEON(SB), NOSPLIT, $0-64
    MOVD q0+0(FP), R0
    MOVD q1+8(FP), R1
    MOVD keys+16(FP), R2
    MOVD scores0+24(FP), R3
    MOVD scores1+32(FP), R4
    MOVD dk+40(FP), R5
    MOVD stride+48(FP), R6
    MOVD count+56(FP), R7
    LSL $2, R6, R6

pair_score_group:
    MOVD R0, R8
    MOVD R1, R9
    MOVD R2, R10
    ADD R6, R10, R11
    ADD R6, R11, R12
    ADD R6, R12, R13
    ADD R6, R13, R2
    MOVD R5, R14
    VMOVI $0, V8.B16
    VMOVI $0, V9.B16
    VMOVI $0, V10.B16
    VMOVI $0, V11.B16
    VMOVI $0, V12.B16
    VMOVI $0, V13.B16
    VMOVI $0, V14.B16
    VMOVI $0, V15.B16
    VMOVI $0, V16.B16
    VMOVI $0, V17.B16
    VMOVI $0, V18.B16
    VMOVI $0, V19.B16
    VMOVI $0, V20.B16
    VMOVI $0, V21.B16
    VMOVI $0, V22.B16
    VMOVI $0, V23.B16

pair_score_features:
    MHA_WIDEN4(R8, V24, V25)
    MHA_WIDEN4(R9, V26, V27)
    MHA_PAIR_SCORE(R10, V8, V9, V16, V17)
    MHA_PAIR_SCORE(R11, V10, V11, V18, V19)
    MHA_PAIR_SCORE(R12, V12, V13, V20, V21)
    MHA_PAIR_SCORE(R13, V14, V15, V22, V23)
    SUBS $4, R14, R14
    BNE pair_score_features
    MHA_PAIR_SCORE_STORE(8,9,10,11,12,13,14,15,R3)
    MHA_PAIR_SCORE_STORE(16,17,18,19,20,21,22,23,R4)
    SUBS $4, R7, R7
    BNE pair_score_group
    RET
