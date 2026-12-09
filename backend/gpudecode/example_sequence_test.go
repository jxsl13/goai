package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// A simple provider tracks token count and the IDs of its reserved pages.
type pageTable struct {
	pageIDs []int
	tokens  int
}

func (p *pageTable) Len() int { return p.tokens }
func (p *pageTable) Release() {
	p.pageIDs = nil
	p.tokens = 0
}

func ExampleBatchSequence() {
	var seq gpudecode.BatchSequence = &pageTable{pageIDs: []int{9, 2}, tokens: 17}
	fmt.Println(seq.Len())
	seq.Release()
	fmt.Println(seq.Len())
	// Output:
	// 17
	// 0
}
