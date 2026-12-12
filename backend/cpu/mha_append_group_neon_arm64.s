//go:build !goexperiment.simd

#include "textflag.h"
#include "go_asm.h"

#define MHA_QUAD_SCORE_STORE(A,B,C,D,DST) \
    WORD $(0x6e60d400 | B<<16 | A<<5 | 24); \
    WORD $(0x6e60d400 | D<<16 | C<<5 | 25); \
    WORD $(0x6e60d400 | 25<<16 | 24<<5 | 24); \
    VST1.P [V24.D2], 16(DST)

// Four query heads score two keys at a time. Each score uses four
// float64 accumulation lanes, reduced in the same order as dot4T.
TEXT ·mhaScoresFourQueriesNEON(SB), NOSPLIT, $0-56
    MOVD queries+0(FP), R0
    MOVD keys+8(FP), R1
    MOVD scores+16(FP), R2
    MOVD dk+24(FP), R3
    MOVD keyStride+32(FP), R4
    MOVD scoreStride+40(FP), R5
    MOVD count+48(FP), R6
    LSL $2, R4, R4
    LSL $3, R5, R5
    MOVD R2, R14
    ADD R5, R14, R15
    ADD R5, R15, R16
    ADD R5, R16, R17

quad_score_group:
    MOVD R1, R7
    ADD R4, R7, R8
    ADD R4, R8, R1
    MOVD R3, R9
    MOVD R0, R10
    ADD $(8*const_mhaFourHeadMaxWidth), R10, R11
    ADD $(8*const_mhaFourHeadMaxWidth), R11, R12
    ADD $(8*const_mhaFourHeadMaxWidth), R12, R13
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
quad_score_features:
    VLD1.P 32(R10), [V16.D2, V17.D2]
    VLD1.P 32(R11), [V18.D2, V19.D2]
    VLD1.P 32(R12), [V20.D2, V21.D2]
    VLD1.P 32(R13), [V22.D2, V23.D2]
    VLD1.P 16(R7), [V28.S4]
    VFCVTL V28.S2, V24.D2
    VFCVTL2 V28.S4, V25.D2
    VFMLA V16.D2, V24.D2, V0.D2
    VFMLA V17.D2, V25.D2, V1.D2
    VFMLA V18.D2, V24.D2, V4.D2
    VFMLA V19.D2, V25.D2, V5.D2
    VFMLA V20.D2, V24.D2, V8.D2
    VFMLA V21.D2, V25.D2, V9.D2
    VFMLA V22.D2, V24.D2, V12.D2
    VFMLA V23.D2, V25.D2, V13.D2
    VLD1.P 16(R8), [V28.S4]
    VFCVTL V28.S2, V24.D2
    VFCVTL2 V28.S4, V25.D2
    VFMLA V16.D2, V24.D2, V2.D2
    VFMLA V17.D2, V25.D2, V3.D2
    VFMLA V18.D2, V24.D2, V6.D2
    VFMLA V19.D2, V25.D2, V7.D2
    VFMLA V20.D2, V24.D2, V10.D2
    VFMLA V21.D2, V25.D2, V11.D2
    VFMLA V22.D2, V24.D2, V14.D2
    VFMLA V23.D2, V25.D2, V15.D2
    SUBS $4, R9, R9
    BNE quad_score_features
    MHA_QUAD_SCORE_STORE(0, 1, 2, 3, R14)
    MHA_QUAD_SCORE_STORE(4, 5, 6, 7, R15)
    MHA_QUAD_SCORE_STORE(8, 9, 10, 11, R16)
    MHA_QUAD_SCORE_STORE(12, 13, 14, 15, R17)
    SUBS $2, R6, R6
    BNE quad_score_group
    RET

#define MHA_QUAD_STORE(LO, HI, DST) \
    VFCVTN LO.D2, V24.S2; \
    VFCVTN2 HI.D2, V24.S4; \
    VST1.P [V24.S4], 16(DST)

#define MHA_QUAD_VALUE(SRC, S, A0, A1, B0, B1, C0, C1, D0, D1) \
    VFCVTL SRC.S2, V27.D2; \
    VFCVTL2 SRC.S4, SRC.D2; \
    WORD $(0x4fdc1000 | 27<<5 | A0); \
    WORD $(0x4fdc1000 | S<<5 | A1); \
    WORD $(0x4fdd1000 | 27<<5 | B0); \
    WORD $(0x4fdd1000 | S<<5 | B1); \
    WORD $(0x4fde1000 | 27<<5 | C0); \
    WORD $(0x4fde1000 | S<<5 | C1); \
    WORD $(0x4fdf1000 | 27<<5 | D0); \
    WORD $(0x4fdf1000 | S<<5 | D1)

// Twelve features leave registers for four heads and shared value loads.
// Separate eight- and four-feature tails keep the loads inside each head.
TEXT ·mhaWeightedValuesFourHeadsNEON(SB), NOSPLIT, $0-56
    MOVD out+0(FP), R0
    MOVD values+8(FP), R1
    MOVD weights+16(FP), R2
    MOVD dk+24(FP), R3
    MOVD keyStride+32(FP), R4
    MOVD scoreStride+40(FP), R5
    MOVD count+48(FP), R6
    LSL $2, R4, R4
    LSL $3, R5, R5
    LSL $2, R3, R7
    ADD R7, R0, R12
    ADD R7, R12, R13
    ADD R7, R13, R14

quad_values_tiles:
    CMP $12, R3
    BLT quad_values_12_done
    MOVD R1, R7
    MOVD R2, R8
    ADD R5, R8, R9
    ADD R5, R9, R10
    ADD R5, R10, R11
    MOVD R6, R15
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
    VMOVI $0, V16.B16
    VMOVI $0, V17.B16
    VMOVI $0, V18.B16
    VMOVI $0, V19.B16
    VMOVI $0, V20.B16
    VMOVI $0, V21.B16
    VMOVI $0, V22.B16
    VMOVI $0, V23.B16
quad_values_12_row:
    FMOVD.P 8(R8), F28
    FMOVD.P 8(R9), F29
    FMOVD.P 8(R10), F30
    FMOVD.P 8(R11), F31
    VLD1 (R7), [V24.S4, V25.S4, V26.S4]
    MHA_QUAD_VALUE(V24, 24, 0, 1, 6, 7, 12, 13, 18, 19)
    MHA_QUAD_VALUE(V25, 25, 2, 3, 8, 9, 14, 15, 20, 21)
    MHA_QUAD_VALUE(V26, 26, 4, 5, 10, 11, 16, 17, 22, 23)
    ADD R4, R7, R7
    SUBS $1, R15, R15
    BNE quad_values_12_row
    MHA_QUAD_STORE(V0, V1, R0)
    MHA_QUAD_STORE(V2, V3, R0)
    MHA_QUAD_STORE(V4, V5, R0)
    MHA_QUAD_STORE(V6, V7, R12)
    MHA_QUAD_STORE(V8, V9, R12)
    MHA_QUAD_STORE(V10, V11, R12)
    MHA_QUAD_STORE(V12, V13, R13)
    MHA_QUAD_STORE(V14, V15, R13)
    MHA_QUAD_STORE(V16, V17, R13)
    MHA_QUAD_STORE(V18, V19, R14)
    MHA_QUAD_STORE(V20, V21, R14)
    MHA_QUAD_STORE(V22, V23, R14)
    ADD $48, R1, R1
    SUBS $12, R3, R3
    BEQ quad_values_ret
    B quad_values_tiles
quad_values_12_done:
    CMP $8, R3
    BLT quad_values_8_done
    MOVD R1, R7
    MOVD R2, R8
    ADD R5, R8, R9
    ADD R5, R9, R10
    ADD R5, R10, R11
    MOVD R6, R15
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
quad_values_8_row:
    FMOVD.P 8(R8), F28
    FMOVD.P 8(R9), F29
    FMOVD.P 8(R10), F30
    FMOVD.P 8(R11), F31
    VLD1 (R7), [V24.S4, V25.S4]
    MHA_QUAD_VALUE(V24, 24, 0, 1, 4, 5, 8, 9, 12, 13)
    MHA_QUAD_VALUE(V25, 25, 2, 3, 6, 7, 10, 11, 14, 15)
    ADD R4, R7, R7
    SUBS $1, R15, R15
    BNE quad_values_8_row
    MHA_QUAD_STORE(V0, V1, R0)
    MHA_QUAD_STORE(V2, V3, R0)
    MHA_QUAD_STORE(V4, V5, R12)
    MHA_QUAD_STORE(V6, V7, R12)
    MHA_QUAD_STORE(V8, V9, R13)
    MHA_QUAD_STORE(V10, V11, R13)
    MHA_QUAD_STORE(V12, V13, R14)
    MHA_QUAD_STORE(V14, V15, R14)
    ADD $32, R1, R1
    SUBS $8, R3, R3
    BEQ quad_values_ret
    B quad_values_tiles
quad_values_8_done:
    CMP $4, R3
    BLT quad_values_4_done
    MOVD R1, R7
    MOVD R2, R8
    ADD R5, R8, R9
    ADD R5, R9, R10
    ADD R5, R10, R11
    MOVD R6, R15
    VMOVI $0, V0.B16
    VMOVI $0, V1.B16
    VMOVI $0, V2.B16
    VMOVI $0, V3.B16
    VMOVI $0, V4.B16
    VMOVI $0, V5.B16
    VMOVI $0, V6.B16
    VMOVI $0, V7.B16
quad_values_4_row:
    FMOVD.P 8(R8), F28
    FMOVD.P 8(R9), F29
    FMOVD.P 8(R10), F30
    FMOVD.P 8(R11), F31
    VLD1 (R7), [V24.S4]
    MHA_QUAD_VALUE(V24, 24, 0, 1, 2, 3, 4, 5, 6, 7)
    ADD R4, R7, R7
    SUBS $1, R15, R15
    BNE quad_values_4_row
    MHA_QUAD_STORE(V0, V1, R0)
    MHA_QUAD_STORE(V2, V3, R12)
    MHA_QUAD_STORE(V4, V5, R13)
    MHA_QUAD_STORE(V6, V7, R14)
    ADD $16, R1, R1
    SUBS $4, R3, R3
    BEQ quad_values_ret
    B quad_values_tiles
quad_values_4_done:
quad_values_ret:
    RET
