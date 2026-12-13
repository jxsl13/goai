package gpu

import (
	"slices"
	"testing"
	"time"
)

func TestPromptLookupGateProbesWithoutSpeculation(t *testing.T) {
	var g promptLookupGate
	const plain = 30 * time.Millisecond
	guesses := []int{2, 3, 4, 5}
	for pos := range 16 {
		if d := g.draft(guesses, pos); len(d) != 0 {
			t.Fatalf("unconfirmed draft at %d: %v", pos, d)
		}
		g.observePlain(6, plain)
	}
	g.draft(guesses, 16)
	g.observePlain(2, plain)
	g.draft(guesses, 17)
	g.observePlain(3, plain)
	if d := g.draft(guesses, 18); !slices.Equal(d, []int{4, 5}) {
		t.Fatalf("confirmed continuation: %v", d)
	}
	// Rejected recurrent verification took twice as long as an ordinary step.
	g.observeDraft(19, 1, 2*plain)
	for pos := 19; pos < 27; pos++ {
		if g.needsLookup(pos) || len(g.draft(guesses, pos)) != 0 {
			t.Fatalf("unprofitable verification did not back off at %d", pos)
		}
		g.observePlain(6, plain)
	}
	if !g.needsLookup(27) || len(g.draft(guesses, 27)) != 0 {
		t.Fatal("probing should start with an ordinary step")
	}
	g.observePlain(2, plain)
	g.observePlain(3, plain)
	g.observePlain(4, plain)
	if d := g.draft(guesses, 30); !slices.Equal(d, guesses) {
		t.Fatalf("reconfirmed continuation: %v", d)
	}
	g.observeDraft(33, 3, 2*plain)
	if !slices.Equal(g.draft(guesses, 33), guesses) {
		t.Fatal("profitable verification did not open the gate")
	}
}
