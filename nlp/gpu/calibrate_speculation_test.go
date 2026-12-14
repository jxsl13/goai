package gpu

import (
	"slices"
	"testing"
	"time"
)

func TestCalibrationSpeculationUsesMatchedLookupAndKeepsDecoder(t *testing.T) {
	dec := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
	// Repeating this prefix creates an actual verified copy candidate.
	prompt := make([]int, 0, 29)
	for token := 1; token <= 20; token++ {
		prompt = append(prompt, token)
	}
	for token := 1; token <= 9; token++ {
		prompt = append(prompt, token)
	}
	run := calibrationRun{ctx: t.Context(), dec: dec, now: time.Now, deadline: time.Now().Add(time.Second)}
	ordinary, _, ordinaryTime, err := run.speculationSample(prompt, 16, 1, SpeculativeOff)
	if err != nil {
		t.Fatal(err)
	}
	replayed, proposed, adaptiveTime, err := run.speculationSample(prompt, 16, 1, SpeculativeAuto)
	if err != nil {
		t.Fatal(err)
	}
	if dec.closed || dec.active != 0 || proposed < 2 || ordinaryTime <= 0 || adaptiveTime <= 0 ||
		len(ordinary[0]) != 16 || !slices.Equal(ordinary[0], replayed[0]) {
		t.Fatalf("ordinary=%v adaptive=%v proposed=%d closed=%t active=%d times=%v/%v",
			ordinary, replayed, proposed, dec.closed, dec.active, ordinaryTime, adaptiveTime)
	}
}
