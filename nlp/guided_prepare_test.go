package nlp

import (
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func preparedGuide(t *testing.T) (*GrammarGuide, []string) {
	t.Helper()
	vocab := make([]string, 300)
	for i := range vocab {
		vocab[i] = string(rune(i))
		if i >= 256 {
			vocab[i] = []string{`"a`, `":`, `, "`, `{"`, `"}`, `12`, `[1`}[i%7]
		}
	}
	guide, err := NewJSONObjectGuide(vocab)
	if err != nil {
		t.Fatal(err)
	}
	return guide, vocab
}

// Samplers that prepare their masks in the background draw the tokens of
// samplers that build them when sampling, while sharing one guide.
func TestPreparedGuidedMasksMatch(t *testing.T) {
	guide, vocab := preparedGuide(t)
	var wg sync.WaitGroup
	for stream := range 16 {
		wg.Go(func() {
			reference, _ := preparedGuide(t)
			prepared := guide.Sampler(Greedy(), 0).(*guidedSampler)
			plain := reference.Sampler(Greedy(), 0).(*guidedSampler)
			logits := make([]float64, len(vocab))
			for step := range 60 {
				for id := range logits {
					logits[id] = float64((id*id*13 + id*step*7 + stream*id*5 + step) % 997)
				}
				prepared.PrepareGuidedMask()
				prepared.PrepareGuidedMask() // a retried step asks again
				var got, want int
				switch step % 4 {
				case 0:
					got, want = prepared.Sample(logits), plain.Sample(logits)
				case 1:
					if got, want := prepared.GuidedMask(), plain.GuidedMask(); !slices.Equal(got, want) {
						t.Errorf("stream %d step %d: masks differ", stream, step)
						return
					}
					want = plain.Sample(logits)
					got = want
					prepared.AcceptGuidedToken(want)
				case 2:
					want = plain.Sample(logits)
					got = want
					prepared.AcceptGuidedToken(want)
				case 3:
					want = plain.Sample(logits)
					got = want
					if !prepared.TryAcceptGuidedToken(want) {
						t.Errorf("stream %d step %d: token %d rejected", stream, step, want)
						return
					}
				}
				if got != want {
					t.Errorf("stream %d step %d: drew %d, want %d", stream, step, got, want)
					return
				}
				if plain.EOSEmitted() {
					break
				}
			}
			// A cancelled request leaves its last build unread.
			prepared.PrepareGuidedMask()
		})
	}
	wg.Wait()
}

// PrepareGuidedMask returns before the mask exists, and the mask is complete
// without another call to the sampler.
func TestPrepareGuidedMaskRunsInBackground(t *testing.T) {
	guide, _ := preparedGuide(t)
	s := guide.Sampler(Greedy(), 0).(*guidedSampler)
	guide.masks.mu.Lock() // the build cannot pass the shared cache yet
	s.PrepareGuidedMask()
	if s.building == nil || len(s.masks) != 0 {
		t.Fatal("no mask is being built")
	}
	guide.masks.mu.Unlock()
	for start := time.Now(); len(s.building) == 0; time.Sleep(time.Millisecond) {
		if time.Since(start) > 10*time.Second {
			t.Fatal("the background build did not finish")
		}
	}
	if s.CanProbeGuidedToken(300) {
		t.Fatal("a prepared mask is not used")
	}

	// Regex samplers share their guide's state graph, so it stays on the
	// calling goroutine.
	regex, err := NewRegexGuide("a+", []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	r := regex.Sampler(Greedy(), -1).(*guidedSampler)
	if r.PrepareGuidedMask(); r.building != nil {
		t.Fatal("regex guide builds in the background")
	}
}

func TestGrammarMasksBuildOnce(t *testing.T) {
	var m grammarMasks
	var builds atomic.Int32
	release := make(chan struct{})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			mask := m.load("k", func() []uint32 {
				builds.Add(1)
				<-release
				return []uint32{7}
			})
			if !slices.Equal(mask, []uint32{7}) {
				t.Errorf("got mask %v", mask)
			}
		})
	}
	time.Sleep(20 * time.Millisecond)
	close(release)
	wg.Wait()
	if builds.Load() != 1 || len(m.building) != 0 || m.bytes != 5 {
		t.Fatalf("%d builds, %d pending, %d bytes", builds.Load(), len(m.building), m.bytes)
	}
}
