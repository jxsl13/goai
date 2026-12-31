//go:build darwin && cgo

package gpu

import (
	"fmt"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

// Queue every client before starting the scheduler to isolate joint
// scoring from arrival timing. One output measures the first response.
func BenchmarkMappedDensePromptPeers(b *testing.B) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	d := openDenseReplayBatch(b, path, 16, 512)
	if d.denseSampleRows == 0 {
		b.Skip("requires mapped dense prompt scoring")
	}
	for _, clients := range []int{2, 3, 4, 8, 16} {
		for _, rows := range []int{3, 4, 6, 8, 9, 10, 12} {
			b.Run(fmt.Sprintf("clients=%d/rows=%d", clients, rows), func(b *testing.B) {
				for b.Loop() {
					s, err := newBatchScheduler(d, BatchSchedulerConfig{Speculative: SpeculativeOff})
					if err != nil {
						b.Fatal(err)
					}
					s.borrowed = true
					streams := make([]*BatchStream, clients)
					for i := range streams {
						p := make([]int, rows)
						for j := range p {
							p[j] = 1000 + 32*i + j
						}
						streams[i], err = s.Submit(b.Context(), BatchRequest{Prompt: p, MaxNew: 1})
						if err != nil {
							b.Fatal(err)
						}
					}
					go s.run()
					for _, st := range streams {
						if _, err := st.Next(b.Context()); err != nil {
							s.Close()
							b.Fatal(err)
						}
					}
					s.Close()
					m := s.Metrics()
					if m.PrefillTokens != uint64(clients*(rows-1)) || m.Generated != uint64(clients) {
						b.Fatalf("unexpected accounting: %+v", m)
					}
				}
			})
		}
	}
}
