//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

// A long conversation must not push out the checkpoint that a new one with
// the same system prompt resumes from. The budget holds five states, as it
// does for Qwen3.5-9B.
func TestRecurrentCheckpointsKeepSystemPrompt(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 8192
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	for _, system := range []int{300, 1024, 1100, 2600} {
		for _, slots := range []int{1, 2, 4} {
			for _, turn := range []int{100, 300} {
				t.Run(fmt.Sprintf("system %d slots %d turn %d", system, slots, turn), func(t *testing.T) {
					dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, ctxSize, WithMetalKVPoolBytes(256<<20))
					if err != nil {
						t.Fatal(err)
					}
					b := dec.(*batchedMetalDecoder)
					held := metalPrefixCheckpointBytes - 5*int(b.snapshotBytes())
					b.checkpointBytes = held
					probe := &fiveCheckpoints{prefixProbeDecoder{batchedMetalDecoder: b}}
					cfg := BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 512}
					want := system / 512 * 512
					if system < 512 {
						cfg.SoloPrefillBatch = 256
						want = 256
					}
					s, err := NewBatchScheduler(probe, cfg)
					if err != nil {
						dec.Close()
						t.Fatal(err)
					}
					defer s.Close()
					seed := 1
					text := func(n int) []int {
						out := make([]int, n)
						for i := range out {
							seed = (seed*1103515245 + 12345) & 0x7fffffff
							out[i] = 1 + seed>>8%60
						}
						return out
					}
					ask := func(prompt []int) ([]int, int) {
						stream, err := s.Submit(context.Background(), BatchRequest{Prompt: prompt, MaxNew: 8, SharedPrefix: system})
						if err != nil {
							t.Fatal(err)
						}
						var reply []int
						for {
							token, err := stream.Next(context.Background())
							if err == io.EOF {
								return reply, stream.CachedPromptTokens()
							}
							if err != nil {
								t.Fatal(err)
							}
							reply = append(reply, token)
						}
					}
					shared := text(system)
					chat := append([]int{}, shared...)
					for range 10 {
						chat = append(chat, text(turn)...)
						reply, _ := ask(chat)
						chat = append(chat, reply...)
					}
					_, cached := ask(append(append([]int{}, shared...), text(turn)...))
					t.Logf("reused %d of %d", cached, system)
					if cached < want {
						t.Errorf("a new conversation reused %d tokens of its system prompt, want %d", cached, want)
					}
				})
			}
		}
	}
}

// fiveCheckpoints reports the reduced budget to the scheduler.
type fiveCheckpoints struct{ prefixProbeDecoder }

func (fiveCheckpoints) promptCheckpointCapacity(int64) int { return 5 }
