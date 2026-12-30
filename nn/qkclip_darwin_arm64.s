#include "textflag.h"

// AMX has already quieted any NaN inputs. FMAXNM keeps the numeric
// operand of a comparison with a quiet NaN, matching score > peak.
TEXT ·qkFullTileMax(SB), NOSPLIT, $0-24
	MOVD scores+0(FP), R0
	FMOVD peak+8(FP), F4
	VDUP V4.D[0], V4.D2
	VMOV V4.B16, V5.B16
	VMOV V4.B16, V6.B16
	VMOV V4.B16, V7.B16
	MOVD $64, R1
reduce:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VFMAXNM V0.D2, V4.D2, V4.D2
	VFMAXNM V1.D2, V5.D2, V5.D2
	VFMAXNM V2.D2, V6.D2, V6.D2
	VFMAXNM V3.D2, V7.D2, V7.D2
	SUBS $1, R1, R1
	BNE reduce
	VFMAX V5.D2, V4.D2, V4.D2
	VFMAX V7.D2, V6.D2, V6.D2
	VFMAX V6.D2, V4.D2, V4.D2
	VFMAXP V4.D2, V4.D2, V4.D2
	FMOVD F4, ret+16(FP)
	RET
