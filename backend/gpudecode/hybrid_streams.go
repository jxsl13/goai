package gpudecode

// StreamShape describes residual streams that hyper-connections join. A row
// holds Streams vectors of Dim float32 channels.
type StreamShape struct {
	Rows    int // batch rows
	Streams int // residual streams per row
	Dim     int // channels per stream
}

// BlockIndex locates the indexer keys that rank blocks of KV positions. The
// keys use the page table of the KV cache: page p holds 32 rows of Dim
// binary16 channels in Slabs. A row keeps the projected key of its position
// until its block is complete. The last row then holds the key of the block.
type BlockIndex struct {
	Table       Buffer   // [slots, TableStride] physical page addresses
	Slabs       []Buffer // binary16 storage, one per allocation of the pool
	TableStride int      // pages per slot
	Dim         int      // channels per key
	Block       int      // positions per block, a divisor of 32
	RotaryDim   int      // leading channels that rotate
	PosDiv      float32  // divisor of positions before the rotation
	Eps         float32  // epsilon of the key norm
}

// BlockAttention describes attention over the best Budget blocks of each row
// and the positions after its last complete block.
type BlockAttention struct {
	Rows      int     // batch rows
	Heads     int     // query heads
	KVHeads   int     // key and value heads, a divisor of Heads
	HeadDim   int     // channels per head
	RotaryDim int     // leading channels of a head that rotate
	Block     int     // positions per block
	Budget    int     // most complete blocks that a row reads
	PosDiv    float32 // divisor of positions before the rotation
	Scale     float32 // factor of the scores before the softmax
}

// ScoreFloats is the part of a score buffer that one row needs.
func (a BlockAttention) ScoreFloats() int { return a.Heads * (a.Budget + 1) * a.Block }

// HybridStreamRecorder records the stages that Qwen4 adds to Qwen3.5.
// States hold one (slot, position) pair per row. Use a barrier between
// dependent calls.
type HybridStreamRecorder interface {
	// StreamStep adds block, weighted per stream by twice the sigmoid of the
	// mean weight, to x and then writes the normalized streams. A nil block
	// skips the first part and a nil normed the second one. The weights of a
	// row start at offset and rows are stride floats apart.
	StreamStep(x, block, weights, gain, normed Buffer, shape StreamShape, stride, offset int, eps float32) error
	// StreamGateInput applies SiLU to the leading rank channels of each row
	// after dividing them by the stream count.
	StreamGateInput(down, low Buffer, rows, streams, rank, stride int) error
	// StreamMix gates the normalized streams and writes their mean. It also
	// clears block for the output of the following layer.
	StreamMix(normed, gate, mixed, block Buffer, shape StreamShape) error
	// NGramGate scales value for each stream by its similarity to key. It
	// writes the result and its normalized form, the convolution input.
	NGramGate(x, key, value, queryGain, keyGain, convGain, gated, normed Buffer, shape StreamShape, eps float32) error
	// NGramConv adds gated and a dilated causal convolution of normed to x.
	// Each entry of rows holds the first batch row of the same sequence and
	// its slot. The top bit of the slot marks a sequence without history.
	NGramConv(x, gated, normed, history, filter Buffer, rows []uint32, width, taps, dilation int) error
	// AppendBlockIndex stores keys and completes the blocks that end in states.
	AppendBlockIndex(ix BlockIndex, keys, gain, inv Buffer, states []uint32) error
	// SelectBlocks lists the blocks of each row. The score buffer limits how
	// many rows run at once.
	SelectBlocks(ix BlockIndex, queries, gain, inv, scores, selected Buffer, states []uint32, heads, budget int) error
	// PagedBlockAttention attends over the listed blocks of a binary16 KV
	// pool that already holds the keys and values of all rows. The score
	// buffer limits how many rows run at once, see [BlockAttention.ScoreFloats].
	PagedBlockAttention(q, inv, selected, scores, out, table Buffer, slabs []Buffer, states []uint32, tableStride int, shape BlockAttention) error
}
