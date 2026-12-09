package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// A provider with fixed-size pages can recover its own state from the public handle.
type pageTable struct {
	pageIDs []int
	tokens  int
}

func (p *pageTable) Len() int { return p.tokens }
func (p *pageTable) Release() {
	p.pageIDs = nil
	p.tokens = 0
}

func ExampleBatchedSeq() {
	var state gpudecode.BatchSequence = &pageTable{pageIDs: []int{9, 2}, tokens: 17}
	seq := gpudecode.NewBatchedSeq(state)
	defer seq.Release()

	pages := gpudecode.SequenceState(seq).(*pageTable)
	fmt.Println(seq.Len(), pages.pageIDs)
	// Output: 17 [9 2]
}
