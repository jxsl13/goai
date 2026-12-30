#include "textflag.h"

// Every vector lane tracks a separate parameter. Keep FP64 additions
// in microbatch order and start the first addition with positive zero.
#define WIDEN32 \
 VFCVTL V8.S2, V0.D2; VFCVTL2 V8.S4, V1.D2; \
 VFCVTL V9.S2, V2.D2; VFCVTL2 V9.S4, V3.D2
#define LOAD32 VLD1.P 32(R1), [V8.S4,V9.S4]; WIDEN32
#define LOAD_F16 \
 VLD1.P 16(R1), [V10.H8]; \
 WORD $0x0e217948; /* FCVTL V8.4S, V10.4H */ \
 WORD $0x4e217949; /* FCVTL2 V9.4S, V10.8H */ \
 WIDEN32
#define LOAD_BF16 \
 VLD1.P 16(R1), [V10.H8]; \
 WORD $0x2e613948; /* SHLL V8.4S, V10.4H, #16 */ \
 WORD $0x6e613949; /* SHLL2 V9.4S, V10.8H, #16 */ \
 WIDEN32
#define LOAD64 VLD1.P 64(R1), [V0.D2,V1.D2,V2.D2,V3.D2]

#define ACCUM(LOAD) \
 MOVD dst+0(FP), R0; MOVD src+8(FP), R1; \
 MOVD n+16(FP), R2; MOVBU first+24(FP), R3; \
 VEOR V4.B16, V4.B16, V4.B16; VEOR V5.B16, V5.B16, V5.B16; \
 VEOR V6.B16, V6.B16, V6.B16; VEOR V7.B16, V7.B16, V7.B16; \
 loop: \
 LOAD; \
 CBNZ R3, add; \
 VLD1 (R0), [V4.D2,V5.D2,V6.D2,V7.D2]; \
 add: \
 VFADD V0.D2, V4.D2, V0.D2; VFADD V1.D2, V5.D2, V1.D2; \
 VFADD V2.D2, V6.D2, V2.D2; VFADD V3.D2, V7.D2, V3.D2; \
 VST1.P [V0.D2,V1.D2,V2.D2,V3.D2], 64(R0); \
 SUBS $8, R2, R2; BNE loop; RET

TEXT ·accumF32NEON(SB), NOSPLIT, $0-25
 ACCUM(LOAD32)

TEXT ·accumF64NEON(SB), NOSPLIT, $0-25
 ACCUM(LOAD64)

// Hardware half widening quiets signaling NaNs. The scalar path
// also quiets them when it widens FP32 to FP64. For a non-default
// FPCR, fall back before modifying the running sum.
TEXT ·accumF16NEON(SB), NOSPLIT, $0-33
 MRS FPCR, R4
 CBNZ R4, fallback
 MOVD $1, R4
 MOVB R4, ok+32(FP)
 ACCUM(LOAD_F16)
fallback:
 MOVB ZR, ok+32(FP)
 RET

TEXT ·accumBF16NEON(SB), NOSPLIT, $0-25
 ACCUM(LOAD_BF16)

// Multiply before rounding to FP32, including for half outputs.
TEXT ·meanF32NEON(SB), NOSPLIT, $0-32
 MOVD dst+0(FP), R0
 MOVD src+8(FP), R1
 MOVD n+16(FP), R2
 FMOVD scale+24(FP), F4
 VDUP V4.D[0], V4.D2
mean:
 LOAD64
 VFMUL V4.D2, V0.D2, V0.D2
 VFMUL V4.D2, V1.D2, V1.D2
 VFMUL V4.D2, V2.D2, V2.D2
 VFMUL V4.D2, V3.D2, V3.D2
 VFCVTN V0.D2, V5.S2
 VFCVTN2 V1.D2, V5.S4
 VFCVTN V2.D2, V6.S2
 VFCVTN2 V3.D2, V6.S4
 VST1.P [V5.S4,V6.S4], 32(R0)
 SUBS $8, R2, R2
 BNE mean
 RET
