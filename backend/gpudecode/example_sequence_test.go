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

func ExampleBatchedLlamaPrefiller() {
	// A service can use packed prefill when its decoder exposes the capability.
	var decoder gpudecode.BatchedLlama
	if prefill, ok := decoder.(gpudecode.BatchedLlamaPrefiller); ok {
		seq := prefill.NewSequence()
		defer seq.Release()
		next, err := prefill.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{{1, 12, 42}})
		fmt.Println(next, err)
		return
	}
	fmt.Println("Packed prefill is unavailable")
	// Output: Packed prefill is unavailable
}

type timingPositioner struct{}

func (timingPositioner) AdvanceUncomputed(sequence gpudecode.BatchSequence, position int) error {
	seq, ok := sequence.(*pageTable)
	if !ok || seq.Len() != 0 || position < 0 {
		return fmt.Errorf("invalid timing sequence")
	}
	seq.tokens = position
	return nil
}

func ExamplePositioner() {
	var positioner gpudecode.Positioner = timingPositioner{}
	seq := &pageTable{pageIDs: []int{9, 2}}
	if err := positioner.AdvanceUncomputed(seq, 32); err != nil {
		panic(err)
	}
	fmt.Println(seq.Len())
	// Output: 32
}
