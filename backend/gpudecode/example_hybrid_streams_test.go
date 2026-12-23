package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Size the score buffer for a prompt chunk. Each head scores the selected
// blocks and the positions after the last complete one.
func ExampleBlockAttention_ScoreFloats() {
	shape := gpudecode.BlockAttention{Rows: 512, Heads: 32, KVHeads: 4, HeadDim: 128, Block: 4, Budget: 512}
	fmt.Println(shape.ScoreFloats(), shape.Rows*shape.ScoreFloats()*4>>20, "MiB")
	// Output: 65664 128 MiB
}
