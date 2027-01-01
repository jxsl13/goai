#include "textflag.h"

#define CHECK_SELF(D, S) WORD $(0x4e60e400 | (S)<<16 | (S)<<5 | (D))

#define WEIGHTS32 \
	VLD1 (R0), [V8.S4, V9.S4]; \
	VFCVTL V8.S2, V0.D2; VFCVTL2 V8.S4, V1.D2; \
	VFCVTL V9.S2, V2.D2; VFCVTL2 V9.S4, V3.D2
#define WEIGHTS64 VLD1 (R0), [V0.D2, V1.D2, V2.D2, V3.D2]
#define STORE32 \
	VFCVTN V0.D2, V8.S2; VFCVTN2 V1.D2, V8.S4; \
	VFCVTN V2.D2, V9.S2; VFCVTN2 V3.D2, V9.S4; \
	VST1.P [V8.S4, V9.S4], 32(R0)
#define STORE64 VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)

// Round alpha*fast before accumulating (1-alpha)*slow. If a result
// is NaN, replay from that group before either copy has been changed.
#define SYNC(LOAD, STORE) \
	MOVD fast+0(FP), R0; MOVD slow+8(FP), R1; MOVD n+32(FP), R2; MOVD ZR, R3; \
	FMOVD alpha+16(FP), F16; VDUP V16.D[0], V16.D2; \
	FMOVD beta+24(FP), F17; VDUP V17.D[0], V17.D2; \
	loop: LOAD; VLD1 (R1), [V4.D2, V5.D2, V6.D2, V7.D2]; \
	VFMUL V16.D2, V0.D2, V0.D2; VFMUL V16.D2, V1.D2, V1.D2; \
	VFMUL V16.D2, V2.D2, V2.D2; VFMUL V16.D2, V3.D2, V3.D2; \
	VFMLA V4.D2, V17.D2, V0.D2; VFMLA V5.D2, V17.D2, V1.D2; \
	VFMLA V6.D2, V17.D2, V2.D2; VFMLA V7.D2, V17.D2, V3.D2; \
	CHECK_SELF(12, 0); CHECK_SELF(13, 1); CHECK_SELF(14, 2); CHECK_SELF(15, 3); \
	VAND V13.B16, V12.B16, V12.B16; VAND V15.B16, V14.B16, V14.B16; \
	VAND V14.B16, V12.B16, V12.B16; WORD $0x6e31a98c; /* UMINV B12, V12.16B */ \
	VMOV V12.B[0], R7; CBZ R7, done; \
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R1); STORE; \
	ADD $8, R3, R3; CMP R2, R3; BLT loop; \
	done: MOVD R3, done+40(FP); RET

// Widen eight fast weights into the initial FP64 slow copy.
TEXT ·lookaheadCaptureNEON(SB), NOSPLIT, $0-24
	MOVD fast+0(FP), R0
	MOVD slow+8(FP), R1
	MOVD n+16(FP), R2
loop:
	WEIGHTS32
	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R1)
	ADD $32, R0
	SUBS $8, R2
	BNE loop
	RET

TEXT ·lookahead32NEON(SB), NOSPLIT, $0-48
	SYNC(WEIGHTS32, STORE32)

TEXT ·lookahead64NEON(SB), NOSPLIT, $0-48
	SYNC(WEIGHTS64, STORE64)
