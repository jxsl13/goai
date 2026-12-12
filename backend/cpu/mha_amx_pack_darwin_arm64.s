//go:build !goexperiment.simd

#include "textflag.h"

#define WIDEN_STORE4(SRC, PTR) \
    VFCVTL SRC.S2, V12.D2; \
    VFCVTL2 SRC.S4, V13.D2; \
    VST1 [V12.D2, V13.D2], (PTR)

// Pack each group of four features into separate dot-product lanes.
TEXT ·packF32AMXAttentionLanes(SB), NOSPLIT, $0-40
    MOVD dst+0(FP), R0
    MOVD src+8(FP), R1
    MOVD width+16(FP), R2
    MOVD features+24(FP), R3
    MOVD stride+32(FP), R4
    LSL $2, R4, R4
    LSL $3, R2, R5
    MUL R5, R3, R6
    LSR $2, R6, R6
pack_features4:
    MOVD R0, R7
    MOVD R1, R8
    MOVD R2, R12
pack_rows4:
    ADD R4, R8, R9
    ADD R4, R9, R10
    ADD R4, R10, R11
    VLD1 (R8), [V0.S4]
    VLD1 (R9), [V1.S4]
    VLD1 (R10), [V2.S4]
    VLD1 (R11), [V3.S4]
    VZIP1 V1.S4, V0.S4, V4.S4
    VZIP2 V1.S4, V0.S4, V5.S4
    VZIP1 V3.S4, V2.S4, V6.S4
    VZIP2 V3.S4, V2.S4, V7.S4
    VZIP1 V6.D2, V4.D2, V8.D2
    VZIP2 V6.D2, V4.D2, V9.D2
    VZIP1 V7.D2, V5.D2, V10.D2
    VZIP2 V7.D2, V5.D2, V11.D2
    WIDEN_STORE4(V8, R7)
    ADD R6, R7, R13
    WIDEN_STORE4(V9, R13)
    ADD R6, R13, R13
    WIDEN_STORE4(V10, R13)
    ADD R6, R13, R13
    WIDEN_STORE4(V11, R13)
    ADD $32, R7, R7
    ADD R4, R11, R8
    SUBS $4, R12, R12
    BNE pack_rows4
    ADD R5, R0, R0
    ADD $16, R1, R1
    SUBS $4, R3, R3
    BNE pack_features4
    RET

TEXT ·packF32AMXAttentionValues(SB), NOSPLIT, $0-32
    MOVD dst+0(FP), R0
    MOVD src+8(FP), R1
    MOVD rows+16(FP), R2
    MOVD stride+24(FP), R3
    LSL $2, R3, R3
pack_values_row:
    MOVD R1, R4
    MOVD $2, R5
pack_values_16:
    VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
    VFCVTL V0.S2, V4.D2
    VFCVTL2 V0.S4, V5.D2
    VFCVTL V1.S2, V6.D2
    VFCVTL2 V1.S4, V7.D2
    VFCVTL V2.S2, V8.D2
    VFCVTL2 V2.S4, V9.D2
    VFCVTL V3.S2, V10.D2
    VFCVTL2 V3.S4, V11.D2
    VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R0)
    VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
    SUBS $1, R5, R5
    BNE pack_values_16
    ADD R3, R1, R1
    SUBS $1, R2, R2
    BNE pack_values_row
    RET

TEXT ·unpackF32AMXAttention(SB), NOSPLIT, $0-40
    MOVD dst+0(FP), R0
    MOVD src+8(FP), R1
    MOVD rows+16(FP), R2
    MOVD width+24(FP), R3
    MOVD stride+32(FP), R4
    LSL $2, R4, R4
unpack_attention_row:
    MOVD R0, R5
    MOVD R3, R6
unpack_attention_16:
    VLD1.P 64(R1), [V0.D2, V1.D2, V2.D2, V3.D2]
    VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
    VFCVTN V0.D2, V8.S2
    VFCVTN2 V1.D2, V8.S4
    VFCVTN V2.D2, V9.S2
    VFCVTN2 V3.D2, V9.S4
    VFCVTN V4.D2, V10.S2
    VFCVTN2 V5.D2, V10.S4
    VFCVTN V6.D2, V11.S2
    VFCVTN2 V7.D2, V11.S4
    VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R5)
    SUBS $16, R6, R6
    BNE unpack_attention_16
    ADD R4, R0, R0
    SUBS $1, R2, R2
    BNE unpack_attention_row
    RET

#define AMX_SCORE_ADD(DST, A, B) WORD $(0x4e60d400 | (B)<<16 | (A)<<5 | (DST))

TEXT ·scaleAMXAttentionScoresNEON(SB), NOSPLIT, $0-56
    MOVD score0+0(FP), R0
    MOVD score1+8(FP), R1
    MOVD score2+16(FP), R2
    MOVD score3+24(FP), R3
    MOVD count+32(FP), R4
    FMOVD scale+40(FP), F16
    VDUP V16.D[0], V16.D2
    MOVD $0xfff0000000000000, R5
    VDUP R5, V20.D2
    VMOV V20.B16, V21.B16
    VMOV V20.B16, V22.B16
    VMOV V20.B16, V23.B16
merge_amx8:
    VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
    VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
    VLD1.P 64(R2), [V8.D2, V9.D2, V10.D2, V11.D2]
    VLD1.P 64(R3), [V12.D2, V13.D2, V14.D2, V15.D2]
    AMX_SCORE_ADD(0, 0, 4)
    AMX_SCORE_ADD(1, 1, 5)
    AMX_SCORE_ADD(2, 2, 6)
    AMX_SCORE_ADD(3, 3, 7)
    AMX_SCORE_ADD(8, 8, 12)
    AMX_SCORE_ADD(9, 9, 13)
    AMX_SCORE_ADD(10, 10, 14)
    AMX_SCORE_ADD(11, 11, 15)
    AMX_SCORE_ADD(0, 0, 8)
    AMX_SCORE_ADD(1, 1, 9)
    AMX_SCORE_ADD(2, 2, 10)
    AMX_SCORE_ADD(3, 3, 11)
    VFMUL V16.D2, V0.D2, V0.D2
    VFMUL V16.D2, V1.D2, V1.D2
    VFMUL V16.D2, V2.D2, V2.D2
    VFMUL V16.D2, V3.D2, V3.D2
    VFMAX V0.D2, V20.D2, V20.D2
    VFMAX V1.D2, V21.D2, V21.D2
    VFMAX V2.D2, V22.D2, V22.D2
    VFMAX V3.D2, V23.D2, V23.D2
    VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
    SUBS $8, R4, R4
    BNE merge_amx8
    VFMAX V21.D2, V20.D2, V20.D2
    VFMAX V23.D2, V22.D2, V22.D2
    VFMAX V22.D2, V20.D2, V20.D2
    VFMAXP V20.D2, V20.D2, V20.D2
    FMOVD F20, peak+48(FP)
    RET
