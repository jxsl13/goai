//go:build !race

package nlp_test

import (
	"fmt"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp"
)

// TestBPEThroughputGuard checks the uninstrumented dev-box encode and decode
// rates. TestGPT2CorpusRoundTrip checks every token ID and decoded byte in
// all builds, including race and short runs.
func TestBPEThroughputGuard(t *testing.T) {
	if testing.Short() {
		t.Skip("throughput floors are calibrated for an uninstrumented dev box")
	}
	tk, err := nlp.LoadGPT2("testdata/gpt2_ranks.txt")
	if err != nil {
		t.Skipf("gpt2 ranks unavailable (run make golden): %v", err)
	}
	text := t882Corpus()
	mb := float64(len(text)) / 1e6

	const encodeFloor = 15.0
	best := 0.0
	var toks []int
	for i := 0; i < 3; i++ {
		st := time.Now()
		toks = tk.Encode(text)
		if r := mb / time.Since(st).Seconds(); r > best {
			best = r
		}
	}
	fmt.Printf("BPEGUARD encode %.1f MB/s (floor %.0f)  tokens=%d\n", best, encodeFloor, len(toks))

	if best < encodeFloor {
		t.Errorf("BPE encode %.1f MB/s is below the %.0f MB/s floor — an order-of-magnitude "+
			"regression, not machine noise", best, encodeFloor)
	}

	bestD := 0.0
	for i := 0; i < 3; i++ {
		st := time.Now()
		_ = tk.Decode(toks)
		if r := mb / time.Since(st).Seconds(); r > bestD {
			bestD = r
		}
	}
	fmt.Printf("BPEGUARD decode %.1f MB/s (floor 250)\n", bestD)
	if bestD < 250 {
		t.Errorf("BPE decode %.1f MB/s is below the 250 MB/s floor", bestD)
	}
}
