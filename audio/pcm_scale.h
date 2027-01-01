// Fixed-point SCVTF Vreg.4S, Vreg.4S, #shift. Each signed lane
// converts directly to float32 with a factor of 2^-shift.
#define PCM_SCALE(reg, shift) WORD $(0x4f00e400 | (64-(shift))<<16 | (reg)<<5 | (reg))
