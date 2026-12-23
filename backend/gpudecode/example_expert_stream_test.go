package gpudecode_test

import (
	"fmt"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func ExampleExpertStreamStats() {
	// Two readings of ExpertStream.Stats, before and after 100 tokens.
	before := gpudecode.ExpertStreamStats{Hits: 1000, Misses: 9000, ReadWait: 2 * time.Second}
	after := gpudecode.ExpertStreamStats{Hits: 32200, Misses: 9800, ReadWait: 2500 * time.Millisecond}
	hits, misses := after.Hits-before.Hits, after.Misses-before.Misses
	fmt.Printf("%.1f%% in memory, %v per token\n", 100*float64(hits)/float64(hits+misses), (after.ReadWait-before.ReadWait)/100)
	// Output: 97.5% in memory, 5ms per token
}
