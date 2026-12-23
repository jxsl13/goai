package gpudecode

// Mamba2Geometry describes a chunk of one sequence with 128 state channels.
type Mamba2Geometry struct {
	Rows      int     // Rows is the number of input tokens in the chunk.
	Heads     int     // Heads is the number of recurrent mixer heads.
	HeadWidth int     // HeadWidth is the number of output channels per head.
	Groups    int     // Groups is the number of groups sharing B and C projections.
	Taps      int     // Taps is the length of each depthwise convolution filter.
	Epsilon   float32 // Epsilon stabilizes the grouped gated RMS normalization.
	Reset     bool    // Reset treats history and recurrent state as zero.
}

// Mamba2Buffers holds device storage for a packed-input Mamba-2 mix.
// Let inner be Heads*HeadWidth and conv be inner+256*Groups. Every buffer
// stores float32 values. History and NextHistory must be disjoint.
type Mamba2Buffers struct {
	Projected   Buffer // Projected holds Rows of [gate, convolution input, per-head timestep].
	Filter      Buffer // Filter holds conv channels of Taps coefficients, oldest first.
	Bias        Buffer // Bias holds one convolution bias per channel.
	History     Buffer // History holds the preceding Taps-1 convolution input rows.
	NextHistory Buffer // NextHistory receives the Taps-1 rows for the following chunk.
	Decay       Buffer // Decay holds the continuous-time state decay for each head.
	Skip        Buffer // Skip holds the direct input coefficient for each head.
	DeltaBias   Buffer // DeltaBias is added to each head's timestep before softplus.
	Gain        Buffer // Gain holds inner learned output normalization coefficients.
	State       Buffer // State holds 128 state values per output channel and is updated in place.
	Output      Buffer // Output receives Rows by inner normalized mixer values.
}

// Mamba2Mixer records depthwise convolution, the SSD state update and
// grouped gated normalization.
type Mamba2Mixer interface {
	// Mamba2Mix records one chunk without submitting the command buffer.
	Mamba2Mix(Mamba2Buffers, Mamba2Geometry) error
}
