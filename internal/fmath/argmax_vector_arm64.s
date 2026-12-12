#include "textflag.h"

// Reduce one block at a time, keeping its start only when it exceeds
// the previous maximum. A NaN makes the caller repeat the reduction
// with its NaN-aware scalar path.
TEXT ·argmaxBlocksF32NEON(SB), NOSPLIT, $0-28
	MOVD values+0(FP), R0
	MOVD blocks+8(FP), R1
	MOVD $0, R2
	MOVD $-1, R3
	MOVD $0xff800000, R6
	VDUP R6, V16.S4
block_f32:
	MOVD $8, R4
	VMOV V16.B16, V4.B16
	VMOV V16.B16, V5.B16
	VMOV V16.B16, V6.B16
	VMOV V16.B16, V7.B16
group_f32:
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMAX V0.S4, V4.S4, V4.S4
	VFMAX V1.S4, V5.S4, V5.S4
	VFMAX V2.S4, V6.S4, V6.S4
	VFMAX V3.S4, V7.S4, V7.S4
	SUBS $1, R4, R4
	BNE group_f32
	VFMAX V5.S4, V4.S4, V4.S4
	VFMAX V7.S4, V6.S4, V6.S4
	VFMAX V6.S4, V4.S4, V4.S4
	VFMAXP V4.S4, V4.S4, V4.S4
	VFMAXP V4.S4, V4.S4, V4.S4
	FCMPS F16, F4
	BVS nan_f32
	BLE next_f32
	MOVD R2, R3
	VDUP V4.S[0], V16.S4
next_f32:
	ADD $128, R2, R2
	SUBS $1, R1, R1
	BNE block_f32
	B done_f32
nan_f32:
	MOVD $-1, R3
done_f32:
	MOVD R3, start+16(FP)
	FMOVS F16, peak+24(FP)
	RET

TEXT ·argmaxBlocksF64NEON(SB), NOSPLIT, $0-32
	MOVD values+0(FP), R0
	MOVD blocks+8(FP), R1
	MOVD $0, R2
	MOVD $-1, R3
	MOVD $0xfff0000000000000, R6
	VDUP R6, V16.D2
block_f64:
	MOVD $16, R4
	VMOV V16.B16, V4.B16
	VMOV V16.B16, V5.B16
	VMOV V16.B16, V6.B16
	VMOV V16.B16, V7.B16
group_f64:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VFMAX V0.D2, V4.D2, V4.D2
	VFMAX V1.D2, V5.D2, V5.D2
	VFMAX V2.D2, V6.D2, V6.D2
	VFMAX V3.D2, V7.D2, V7.D2
	SUBS $1, R4, R4
	BNE group_f64
	VFMAX V5.D2, V4.D2, V4.D2
	VFMAX V7.D2, V6.D2, V6.D2
	VFMAX V6.D2, V4.D2, V4.D2
	VFMAXP V4.D2, V4.D2, V4.D2
	FCMPD F16, F4
	BVS nan_f64
	BLE next_f64
	MOVD R2, R3
	VDUP V4.D[0], V16.D2
next_f64:
	ADD $128, R2, R2
	SUBS $1, R1, R1
	BNE block_f64
	B done_f64
nan_f64:
	MOVD $-1, R3
done_f64:
	MOVD R3, start+16(FP)
	FMOVD F16, peak+24(FP)
	RET
