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

// TestCalibrationSpeculationCountsRunsBelowClockResolution pins a clock that
// never advances, as Windows' coarse timer can for a fast decoder: a measured
// run must still be a sample, not the zero that means none was taken.
func TestCalibrationSpeculationCountsRunsBelowClockResolution(t *testing.T) {
	dec := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
	start := time.Now()
	run := calibrationRun{ctx: t.Context(), dec: dec, now: func() time.Time { return start }, deadline: start.Add(time.Second)}
	for _, mode := range []SpeculativeMode{SpeculativeOff, SpeculativeAuto} {
		_, _, elapsed, err := run.speculationSample([]int{1, 2, 3, 1, 2}, 4, 1, mode)
		if err != nil || elapsed <= 0 {
			t.Fatalf("mode %v: elapsed %v, %v", mode, elapsed, err)
		}
	}
}

func TestCalibrationSpeculationWidths(t *testing.T) {
	// The decoder has 64 context tokens. Each stream consumes 63 KV
	// positions (two pages) before the final token is returned.
	for _, tc := range []struct {
		pages, budget int
		want          []int
	}{
		{1, 0, nil},
		{7, 0, []int{1}},
		{8, 0, []int{1, 4}},
		{63, 0, []int{1, 4, 8, 16}},
		{64, 0, []int{1, 4, 8, 16, 32}},
		{0, 32, []int{1, 4, 8, 16}},
		{0, 33, []int{1, 4, 8, 16, 32}},
		{0, 1, nil},
	} {
		d := &groupedLookupTestDecoder{lookupTestDecoder: lookupTestDecoder{schedulerTestDecoder{slots: 32}}}
		run := calibrationRun{ctx: t.Context(), dec: d, poolPages: tc.pages, tokenBudget: tc.budget, now: time.Now, deadline: time.Now().Add(5 * time.Second)}
		cfg := CalibrationConfig{Capacity: 32, SpeculationPrompt: []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3}}
		var cal Calibration
		if err := run.speculation(&cal, cfg, FitDecodeCost(nil, 1, 0)); err != nil {
			t.Fatal(err)
		}
		var got []int
		for _, sample := range cal.Speculation {
			if !sample.MatchesOutput {
				t.Errorf("width %d: changed output", sample.Streams)
			}
			got = append(got, sample.Streams)
		}
		if !slices.Equal(got, tc.want) || d.active != 0 {
			t.Errorf("pages=%d budget=%d: widths %v, want %v, live=%d", tc.pages, tc.budget, got, tc.want, d.active)
		}
	}
}
