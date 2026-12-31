package gpu

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type scriptedCalibrationDecoder struct {
	now    time.Time
	active int
	calls  int
	drift  time.Duration
}

type scriptedCalibrationSequence struct {
	decoder *scriptedCalibrationDecoder
	length  int
}

func (s *scriptedCalibrationSequence) Len() int { return s.length }
func (s *scriptedCalibrationSequence) Release() { s.decoder.active-- }

func (d *scriptedCalibrationDecoder) Ctx() int { return 20000 }

func (d *scriptedCalibrationDecoder) NewSequence() gpudecode.BatchSequence {
	d.active++
	return &scriptedCalibrationSequence{decoder: d}
}

func (d *scriptedCalibrationDecoder) AdvanceUncomputed(sequence gpudecode.BatchSequence, position int) error {
	sequence.(*scriptedCalibrationSequence).length = position
	return nil
}

func (d *scriptedCalibrationDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	panic("calibration only needs greedy decode")
}

func (d *scriptedCalibrationDecoder) Decode(active []gpudecode.BatchSequence, _ []int32) ([]int32, error) {
	live := 0
	for _, sequence := range active {
		s := sequence.(*scriptedCalibrationSequence)
		live += s.length
		s.length++
	}
	d.calls++
	d.now = d.now.Add(scriptedCalibrationTime(len(active), live) + d.drift)
	return nil, nil
}

func (*scriptedCalibrationDecoder) Close() {}

func scriptedCalibrationTime(streams, live int) time.Duration {
	return 20*time.Millisecond + time.Duration(streams)*3*time.Millisecond + time.Duration(live)*time.Microsecond
}

func TestCalibrateRecoversDecodeCurve(t *testing.T) {
	dec := &scriptedCalibrationDecoder{}
	cal, err := calibrate(context.Background(), dec, CalibrationConfig{
		Capacity: 16, InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0),
	}, func() time.Time { return dec.now })
	if err != nil {
		t.Fatal(err)
	}
	grid := CalibrationConfig{Capacity: 16}.grid(dec.Ctx(), 0)
	if dec.active != 0 || len(cal.Decode) != len(grid) || dec.calls != (len(grid)+1)*calibrationSteps || cal.Provisional {
		t.Fatalf("unexpected calibration: %+v, %d calls, %d live sequences", cal, dec.calls, dec.active)
	}
	for i, point := range cal.Decode {
		want := scriptedCalibrationTime(grid[i].streams, grid[i].kvTokens())
		if point.Estimated || point.Step != want {
			t.Errorf("point %d = %+v, want measured %s", i, point, want)
		}
	}
	fit := FitDecodeCost(cal.Decode, 0, 0)
	if got, want := fit.StepTime(6, 7500), scriptedCalibrationTime(6, 7500); got != want {
		t.Errorf("interpolated step = %s, want %s", got, want)
	}
}

func TestCalibrateRejectsDriftAndLoadedGPU(t *testing.T) {
	for _, tc := range []struct {
		name  string
		drift time.Duration
		// later is the drift of the second look at the anchor.
		later time.Duration
		load  int
		want  bool
	}{
		{name: "quiet"},
		// The anchor step takes 23.5 ms.
		{name: "warm GPU", drift: time.Millisecond, later: time.Millisecond},
		{name: "blip at the end", drift: time.Millisecond},
		{name: "growing load", drift: time.Millisecond, later: 2 * time.Millisecond, want: true},
		{name: "loaded GPU", drift: 2 * time.Millisecond, want: true},
		{name: "GPU busy before calibration", load: 11, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dec := &scriptedCalibrationDecoder{}
			cal, err := calibrate(context.Background(), dec, CalibrationConfig{
				Capacity: 4, InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0),
				Progress: func(timing DecodeTiming) {
					if timing.Streams == 4 && timing.KVTokens > 2048 {
						dec.drift = tc.drift
					}
				},
				GPUUtilization: func() int {
					// The second call follows the first look at the anchor.
					if dec.calls > 0 {
						dec.drift = tc.later
					}
					return tc.load
				},
			}, func() time.Time { return dec.now })
			if err != nil || cal.Provisional != tc.want {
				t.Fatalf("provisional = %t, want %t (error %v)", cal.Provisional, tc.want, err)
			}
			if tc.load > 10 && (dec.calls != 0 || !cal.Decode[0].Estimated) {
				t.Fatalf("busy GPU invoked %d decode calls, timing %+v", dec.calls, cal.Decode[0])
			}
		})
	}
}

func TestCalibrateBoundsTimeAndLabelsEstimatedPoints(t *testing.T) {
	dec := &scriptedCalibrationDecoder{}
	budget := 1250 * time.Millisecond
	cal, err := calibrate(context.Background(), dec, CalibrationConfig{
		Capacity: 64, Budget: budget, InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0),
	}, func() time.Time { return dec.now })
	if err != nil {
		t.Fatal(err)
	}
	if cal.Duration > budget+budget/10 || dec.active != 0 || cal.Provisional {
		t.Fatalf("budget %v, elapsed %v, provisional %t, live sequences %d", budget, cal.Duration, cal.Provisional, dec.active)
	}
	var previous time.Duration
	estimated := 0
	for _, point := range cal.Decode {
		if point.Estimated {
			estimated++
		}
		if point.KVTokens != point.Streams*512 {
			continue
		}
		if point.Step < previous {
			t.Errorf("decode at width %d = %s after %s", point.Streams, point.Step, previous)
		}
		previous = point.Step
	}
	if estimated == 0 || estimated == len(cal.Decode) {
		t.Fatalf("expected measured and estimated points, got %+v", cal.Decode)
	}
}

func ExampleCalibrate() {
	dec := &scriptedCalibrationDecoder{}
	cal, err := Calibrate(context.Background(), dec, CalibrationConfig{
		Capacity: 1, InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(len(cal.Decode), dec.active)
	// Output:
	// 2 0
}

type routedCalibrationDecoder struct {
	scriptedCalibrationDecoder
	seen map[int][]int32
}

func (d *routedCalibrationDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	d.seen[len(active)] = append([]int32(nil), tokens...)
	return d.scriptedCalibrationDecoder.Decode(active, tokens)
}

func TestCalibrateCyclesRoutedTokens(t *testing.T) {
	d := &routedCalibrationDecoder{seen: make(map[int][]int32)}
	if _, err := calibrate(t.Context(), d, CalibrationConfig{
		Capacity: 4, Tokens: []int32{7, 19, 53},
		InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0),
	}, func() time.Time { return d.now }); err != nil {
		t.Fatal(err)
	}
	if got := d.seen[1]; !slices.Equal(got, []int32{7}) {
		t.Errorf("single-stream anchor got %v", got)
	}
	if got := d.seen[4]; !slices.Equal(got, []int32{7, 19, 53, 7}) {
		t.Errorf("four-stream probe got %v", got)
	}
}

type timedPromptDecoder struct {
	scriptedCalibrationDecoder
	widths []int
}

func (d *timedPromptDecoder) Prefill(_ []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	rows := len(prompts[0])
	d.widths = append(d.widths, rows)
	d.now = d.now.Add(time.Duration(rows) * time.Millisecond)
	return nil, nil
}

func TestPromptProbeFitsCompleteMixedSample(t *testing.T) {
	for _, tc := range []struct {
		budget time.Duration
		mixed  int
	}{
		{4 * time.Second, 32},
		{3700 * time.Millisecond, 16},
		{3250 * time.Millisecond, 0},
		{7 * time.Second, 256},
	} {
		dec := &timedPromptDecoder{}
		run := calibrationRun{ctx: t.Context(), dec: dec, positioner: dec, tokens: []int32{1},
			now: func() time.Time { return dec.now }, deadline: dec.now.Add(tc.budget), reserve: 100 * time.Millisecond}
		var cal Calibration
		if err := run.prompts(&cal, dec, 2, 1024, 24*time.Millisecond); err != nil {
			t.Fatal(err)
		}
		want := []PromptTiming{{Rows: 256, Prefill: 256 * time.Millisecond}}
		if tc.mixed > 0 {
			mixed := time.Duration(tc.mixed)*time.Millisecond + scriptedCalibrationTime(1, 512)
			if tc.mixed == 256 {
				want[0].Active = 1
				want[0].Mixed = mixed
			} else {
				want = append(want, PromptTiming{Rows: tc.mixed, Active: 1, Mixed: mixed})
			}
		}
		calls := calibrationSteps
		if tc.mixed > 0 {
			calls += calibrationSteps
		}
		if !slices.Equal(cal.Prompt, want) || len(dec.widths) != calls || dec.active != 0 || dec.now.After(run.deadline.Add(-run.reserve)) {
			t.Fatalf("budget %v: got %+v, want %+v, widths %v, live %d", tc.budget, cal.Prompt, want, dec.widths, dec.active)
		}
	}
}

// TestCalibrationMedianCountsStepsBelowClockResolution: a timed step that the
// clock reports as zero (Windows' coarse timer) is a sample, not the zero that
// tells the probes no sample was taken.
func TestCalibrationMedianCountsStepsBelowClockResolution(t *testing.T) {
	start := time.Now()
	run := calibrationRun{ctx: t.Context(), dec: &schedulerTestDecoder{slots: 1},
		now: func() time.Time { return start }, deadline: start.Add(time.Second)}
	got, err := run.median(time.Millisecond, func() (time.Duration, error) { return 0, nil })
	if err != nil || got <= 0 {
		t.Fatalf("median of unresolved steps = %v, %v", got, err)
	}
}

func TestCalibrationSkipsUnaffordableMedianAfterWarmup(t *testing.T) {
	for _, tc := range []struct {
		budget time.Duration
		calls  int
		want   time.Duration
	}{
		{13 * time.Second, calibrationWarm, 0},
		{14 * time.Second, calibrationSteps, time.Second},
	} {
		dec := &scriptedCalibrationDecoder{}
		run := calibrationRun{ctx: t.Context(), dec: dec, now: func() time.Time { return dec.now }, deadline: dec.now.Add(tc.budget), reserve: time.Second}
		calls := 0
		got, err := run.median(time.Millisecond, func() (time.Duration, error) {
			calls++
			elapsed := time.Second
			if calls == calibrationWarm {
				elapsed += 500 * time.Millisecond
			}
			dec.now = dec.now.Add(elapsed)
			return elapsed, nil
		})
		if err != nil || got != tc.want || calls != tc.calls {
			t.Errorf("budget %v: got %v after %d calls, error %v, want %v after %d calls", tc.budget, got, calls, err, tc.want, tc.calls)
		}
	}
}

func TestCalibrationMeasuresFirstWidthAboveSixteen(t *testing.T) {
	for _, capacity := range []int{16, 17, 31, 32, 64} {
		dec := &scriptedCalibrationDecoder{}
		cal, err := calibrate(t.Context(), dec, CalibrationConfig{Capacity: capacity, Budget: time.Minute}, func() time.Time { return dec.now })
		if err != nil {
			t.Fatal(err)
		}
		var widths []int
		for _, point := range cal.Decode {
			if point.KVTokens == 512*point.Streams && !point.Estimated {
				widths = append(widths, point.Streams)
			}
		}
		slices.Sort(widths)
		want := []int{1, 2, 4, 8, 16, 17, 32, 64}
		want = slices.DeleteFunc(want, func(width int) bool { return width > capacity })
		if !slices.Equal(widths, want) || dec.active != 0 {
			t.Fatalf("capacity %d: measured %v, want %v, %d live sequences", capacity, widths, want, dec.active)
		}
	}
}

func TestPromptProbeRecoversMixedTimingAfterIncompletePrefill(t *testing.T) {
	for _, tc := range []struct {
		budget      time.Duration
		slots, rows int
	}{
		{1600 * time.Millisecond, 2, 32},
		{1400 * time.Millisecond, 2, 16},
		{1050 * time.Millisecond, 2, 0},
		{1600 * time.Millisecond, 1, 0},
	} {
		dec := &timedPromptDecoder{}
		run := calibrationRun{ctx: t.Context(), dec: dec, positioner: dec, tokens: []int32{1}, now: func() time.Time { return dec.now }, deadline: dec.now.Add(tc.budget), reserve: 100 * time.Millisecond}
		var cal Calibration
		if err := run.prompts(&cal, dec, tc.slots, 1024, 24*time.Millisecond); err != nil {
			t.Fatal(err)
		}
		var want []PromptTiming
		calls := calibrationWarm
		if tc.rows > 0 {
			want = []PromptTiming{{Rows: tc.rows, Active: 1, Mixed: time.Duration(tc.rows)*time.Millisecond + scriptedCalibrationTime(1, 512)}}
			calls += calibrationSteps
		}
		if !slices.Equal(cal.Prompt, want) || len(dec.widths) != calls || dec.active != 0 || dec.now.After(run.deadline.Add(-run.reserve)) {
			t.Fatalf("budget %v slots %d: got %+v, want %+v, widths %v, live %d", tc.budget, tc.slots, cal.Prompt, want, dec.widths, dec.active)
		}
	}
}

type sharedPromptDecoder struct {
	timedPromptDecoder
	callsMixed int
}

func (*sharedPromptDecoder) mixedPromptRows(active, limit, pending int) int {
	return min(limit-active, pending)
}

func (*sharedPromptDecoder) canMix(active, total int) bool {
	return active == 1 && total == defaultMixedPromptRows
}

func (d *sharedPromptDecoder) mixedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error) {
	if !greedy || decodeRows != 1 || len(active) != 2 || active[0].Len() != 512 || len(groups) != 2 || len(groups[0]) != 1 || len(groups[1]) != defaultMixedPromptRows-1 || len(d.widths) != 0 {
		return nil, nil, fmt.Errorf("unexpected mixed calibration shape or order")
	}
	d.callsMixed++
	d.now = d.now.Add(100 * time.Millisecond)
	return []int32{0}, nil, nil
}

func TestCalibrateSharedPromptFirst(t *testing.T) {
	shared := PromptTiming{Rows: 31, Active: 1, Mixed: 100 * time.Millisecond}
	standalone := PromptTiming{Rows: 256, Prefill: 256 * time.Millisecond}
	for _, tc := range []struct {
		budget     time.Duration
		slots      int
		mixedCalls int
		want       []PromptTiming
	}{
		{time.Second, 2, calibrationWarm, nil},
		{2 * time.Second, 2, calibrationSteps, []PromptTiming{shared}},
		{5 * time.Second, 2, calibrationSteps, []PromptTiming{standalone, shared}},
		{5 * time.Second, 1, 0, []PromptTiming{standalone}},
		{8 * time.Second, 2, calibrationSteps, []PromptTiming{{Rows: 256, Prefill: 256 * time.Millisecond, Active: 1, Mixed: 256*time.Millisecond + scriptedCalibrationTime(1, 512)}, shared}},
	} {
		d := &sharedPromptDecoder{}
		run := calibrationRun{ctx: t.Context(), dec: d, positioner: d, tokens: []int32{1}, now: func() time.Time { return d.now }, deadline: d.now.Add(tc.budget), reserve: 100 * time.Millisecond}
		var cal Calibration
		if err := run.prompts(&cal, d, tc.slots, 1024, 24*time.Millisecond); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(cal.Prompt, tc.want) || d.callsMixed != tc.mixedCalls || d.active != 0 || d.now.After(run.deadline.Add(-run.reserve)) {
			t.Errorf("budget %v slots %d: got %+v, %d shared calls, %d live, want %+v", tc.budget, tc.slots, cal.Prompt, d.callsMixed, d.active, tc.want)
		}
	}
}

func TestCalibrationGridSharedPages(t *testing.T) {
	const context = 9216
	for _, tc := range []struct {
		pages, one, four, sixteen int
	}{
		{0, context, context, context},
		{704, context, 5632, 1408},
		{707, context, 5632, 1408}, // Remainder pages cannot extend every stream.
		{128, 4096, 1024, context}, // Leave the infeasible point for estimation.
		{127, 4064, context, context},
	} {
		var got []int
		for _, point := range (CalibrationConfig{Capacity: 16}).grid(context, tc.pages) {
			if point.position > 512-calibrationMid {
				got = append(got, point.position+calibrationSteps)
			}
		}
		if want := []int{tc.one, tc.four, tc.sixteen}; !slices.Equal(got, want) {
			t.Errorf("%d pages: long probe ends %v, want %v", tc.pages, got, want)
		}
	}
}

func TestCalibrationGridShortPointFitsSharedPages(t *testing.T) {
	for _, tc := range []struct {
		width, context, pages, midpoint int
	}{
		{16, 4096, 0, 512},   // No shared pool.
		{16, 4096, 272, 512}, // A seventeenth page covers the last steps.
		{16, 4096, 271, 507}, // Spare pages cannot extend every stream.
		{16, 4096, 256, 507},
		{17, 4096, 256, 475},
		{32, 4096, 256, 251},
		{64, 4096, 704, 347},
		{64, 4096, 64, 27},
		{64, 4096, 63, 512}, // No page for every slot. Leave it for estimation.
		{4, 128, 128, 123},  // Per-request context is tighter.
		{4, calibrationSteps, 4, calibrationMid},
	} {
		grid := CalibrationConfig{Capacity: tc.width}.grid(tc.context, tc.pages)
		i := slices.IndexFunc(grid, func(p calibrationPoint) bool { return p.streams == tc.width })
		if i < 0 || grid[i].kvTokens() != tc.width*tc.midpoint {
			t.Errorf("%+v: unexpected grid %+v", tc, grid)
		}
	}
}

func TestCalibrationTokenBudget(t *testing.T) {
	for _, limit := range []int{1, 2, 3, 8, 12, 16, 31, 63, 64, 256, 512} {
		dec := &timedPromptDecoder{}
		cal, err := calibrate(t.Context(), dec, CalibrationConfig{
			Capacity: 64, TokenBudget: limit, Budget: time.Minute,
		}, func() time.Time { return dec.now })
		if err != nil {
			t.Fatal(err)
		}
		widest := 0
		for _, point := range cal.Decode {
			if !point.Estimated {
				widest = max(widest, point.Streams)
			}
		}
		if widest != min(64, limit) || len(cal.Decode) > 11 {
			t.Errorf("limit %d: unexpected decode grid %+v", limit, cal.Decode)
		}
		if len(cal.Prompt) == 0 || cal.Prompt[0].Rows != min(256, limit) || cal.Prompt[0].Prefill == 0 {
			t.Fatalf("limit %d: missing standalone probe: %+v", limit, cal.Prompt)
		}
		for _, point := range cal.Prompt {
			if point.Rows+point.Active > limit {
				t.Errorf("limit %d: oversized probe %+v", limit, point)
			}
		}
	}
	dec := &timedPromptDecoder{}
	if _, err := Calibrate(t.Context(), dec, CalibrationConfig{Capacity: 1, TokenBudget: -1}); err == nil {
		t.Fatal("negative token budget accepted")
	}
}

func TestCalibrationPartialSecondTile(t *testing.T) {
	for _, limit := range []int{8, 9, 10, 11, 12, 13, 16, 17, 64} {
		dec := &scriptedCalibrationDecoder{}
		cal, err := calibrate(t.Context(), dec, CalibrationConfig{
			Capacity: 64, TokenBudget: limit, Budget: time.Minute,
		}, func() time.Time { return dec.now })
		if err != nil {
			t.Fatal(err)
		}
		var measured []int
		for _, point := range cal.Decode {
			if !point.Estimated && point.KVTokens == 512*point.Streams {
				measured = append(measured, point.Streams)
			}
		}
		if slices.Contains(measured, 9) != (limit >= 9 && limit <= 12) || !slices.Contains(measured, limit) {
			t.Errorf("limit %d: unexpected widths %v", limit, measured)
		}
	}
}

func TestCalibrationMixedPromptPageBudget(t *testing.T) {
	for _, tc := range []struct {
		pages, context, rows, position int
	}{
		{1, 32, 0, 0},
		{2, 64, 32, 31},
		{8, 256, 224, 31},
		{9, 256, 256, 31},
		{16, 256, 256, 255},
		{24, 256, 256, 511},
		{25, 256, 256, 512},
		{0, 256, 256, 512},
	} {
		d := &timedPromptDecoder{}
		run := calibrationRun{ctx: t.Context(), dec: d, positioner: d, poolPages: tc.pages, tokens: []int32{1}, now: func() time.Time { return d.now }, deadline: d.now.Add(time.Minute)}
		var cal Calibration
		if err := run.prompts(&cal, d, 2, tc.context, 24*time.Millisecond); err != nil {
			t.Fatal(err)
		}
		if len(cal.Prompt) == 0 || cal.Prompt[0].Rows != tc.context || cal.Prompt[0].Prefill <= 0 || d.active != 0 {
			t.Fatalf("pages=%d: %v active=%d", tc.pages, cal.Prompt, d.active)
		}
		var mixed PromptTiming
		for _, sample := range cal.Prompt {
			if sample.Mixed > 0 {
				mixed = sample
			}
		}
		if mixed.Rows != tc.rows || tc.rows > 0 && mixed.Mixed != time.Duration(tc.rows)*time.Millisecond+scriptedCalibrationTime(1, tc.position) {
			t.Errorf("pages=%d: mixed=%+v, want %d prompt rows at position %d", tc.pages, mixed, tc.rows, tc.position)
		}
	}
}

type coldAnchorDecoder struct {
	timedPromptDecoder
	cold time.Duration
}

func (d *coldAnchorDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	if d.calls == 0 {
		d.now = d.now.Add(d.cold)
	}
	return d.scriptedCalibrationDecoder.Decode(active, tokens)
}

func TestCalibrationColdAnchor(t *testing.T) {
	const budget = 4 * time.Second
	// The cold first call would leave less than its own duration in the
	// decode grid's share. Subsequent calls run at normal decode speed.
	for _, drift := range []time.Duration{0, 2 * time.Millisecond} {
		dec := &coldAnchorDecoder{cold: 1400 * time.Millisecond}
		cfg := CalibrationConfig{
			Capacity: 1, Budget: budget,
			InitialCost: FitDecodeCost(nil, float64(23*time.Millisecond), 0),
			Progress: func(point DecodeTiming) {
				if point.KVTokens == 512 {
					dec.drift = drift
				}
			},
		}
		cal, err := calibrate(t.Context(), dec, cfg, func() time.Time { return dec.now })
		if err != nil {
			t.Fatal(err)
		}
		if cal.Provisional != (drift != 0) || cal.Duration > budget || dec.active != 0 ||
			len(cal.Decode) != 2 || cal.Decode[0].Estimated || cal.Decode[1].Estimated ||
			cal.Decode[0].Step != scriptedCalibrationTime(1, 512) || cal.Decode[1].Step != scriptedCalibrationTime(1, 16384)+drift {
			t.Fatalf("drift %v: cold calibration %+v, active %d", drift, cal, dec.active)
		}
	}
}

// These prompts run in a separate forward pass alongside the active
// stream. The measurement must include the cost of both operations.
type separatePromptDecoder struct{ timedPromptDecoder }

func (*separatePromptDecoder) promptProbeOrder() (int, bool)       { return 56, true }
func (*separatePromptDecoder) mixedPromptRows(_, limit, _ int) int { return limit }
func (*separatePromptDecoder) canMix(int, int) bool                { return false }
func (*separatePromptDecoder) mixedStep([]gpudecode.BatchSequence, [][]int32, int, bool) ([]int32, gpudecode.BatchLogits, error) {
	panic("separate prompt probe should not request a shared forward")
}

func TestCalibrateSeparatePromptFirst(t *testing.T) {
	for _, tc := range []struct {
		name                          string
		slots, context, budget, pages int
		duration                      time.Duration
		measured                      bool
	}{
		{"complete", 2, 1024, 0, 0, 2 * time.Second, true},
		{"exact budget", 2, 1024, 57, 0, 2 * time.Second, true},
		{"short budget", 2, 1024, 56, 0, 2 * time.Second, false},
		{"short context", 2, 55, 0, 0, 2 * time.Second, false},
		{"one slot", 1, 1024, 0, 0, 2 * time.Second, false},
		{"one page", 2, 1024, 0, 1, 2 * time.Second, false},
		{"partial", 2, 1024, 0, 0, 600 * time.Millisecond, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &separatePromptDecoder{}
			run := calibrationRun{ctx: t.Context(), dec: d, positioner: d, tokens: []int32{1}, tokenBudget: tc.budget, poolPages: tc.pages, now: func() time.Time { return d.now }, deadline: d.now.Add(tc.duration)}
			got, err := run.sharedPrompt(d, d, tc.slots, tc.context, 56, 24*time.Millisecond)
			if err != nil {
				t.Fatal(err)
			}
			want := PromptTiming{}
			if tc.measured {
				want = PromptTiming{Rows: 56, Active: 1, Mixed: 56*time.Millisecond + scriptedCalibrationTime(1, 512)}
				if len(d.widths) != calibrationSteps || d.calls != calibrationSteps {
					t.Fatalf("prefills %v decode count %d", d.widths, d.calls)
				}
			}
			if got != want || d.active != 0 || d.now.After(run.deadline) {
				t.Fatalf("timing %+v, want %+v, live %d, time %v", got, want, d.active, d.now)
			}
		})
	}
}

func TestMLX4PromptProbeOrder(t *testing.T) {
	b := &batchedMetalDecoder{paged: &metalPagedKV{}, model: &Decoder{
		qwen35: &qwen35Decoder{mlx4Experts: true}, blocks: []block{{moeBank: tailBank{grouped: true}}},
	}}
	if got, wide := b.promptProbeOrder(); got != 56 || !wide {
		t.Fatalf("probe rows %d", got)
	}
	b.paged = nil
	if rows, wide := b.promptProbeOrder(); rows != 0 || wide {
		t.Fatal("unpaged decoder requested a probe")
	}
	b.paged = &metalPagedKV{}
	b.model.blocks[0].moeBank = tailBank{}
	if rows, wide := b.promptProbeOrder(); rows != 0 || wide {
		t.Fatal("unsupported expert kernel requested a probe")
	}
}

func TestCalibrateWidePromptFirst(t *testing.T) {
	for _, tc := range []struct {
		name                          string
		slots, context, budget, pages int
		seconds, want                 int
	}{
		{"wide", 2, 1024, 0, 0, 9, 512},
		{"exact", 2, 512, 512, metalKVPages(512), 9, 512},
		{"short context", 2, 511, 0, 0, 9, 256},
		{"token budget", 2, 1024, 511, 0, 9, 256},
		{"pool", 2, 1024, 0, metalKVPages(512) - 1, 9, 256},
		{"one stream", 1, 1024, 0, 0, 9, 256},
		{"wide warmup only", 2, 1024, 0, 0, 6, 256},
		{"neither fits", 2, 1024, 0, 0, 3, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &separatePromptDecoder{}
			run := calibrationRun{ctx: t.Context(), dec: d, positioner: d, tokens: []int32{1},
				tokenBudget: tc.budget, poolPages: tc.pages, now: func() time.Time { return d.now },
				deadline: d.now.Add(time.Duration(tc.seconds) * time.Second)}
			var cal Calibration
			if err := run.prompts(&cal, d, tc.slots, tc.context, 24*time.Millisecond); err != nil {
				t.Fatal(err)
			}
			got := 0
			for _, sample := range cal.Prompt {
				if sample.Prefill > 0 && got == 0 {
					got = sample.Rows
				}
			}
			if got != tc.want || d.active != 0 || d.now.After(run.deadline) {
				t.Fatalf("first prefill %d, want %d, live %d, timings %+v", got, tc.want, d.active, cal.Prompt)
			}
			if tc.slots > 1 && (len(cal.Prompt) == 0 || cal.Prompt[len(cal.Prompt)-1].Rows != 56) {
				t.Fatalf("missing mixed probe: %+v", cal.Prompt)
			}
		})
	}
}

// An uncomputed prefix can contain KV left by other measurements. A
// screened output projection then has less work on a second visit.
type screenedCalibrationDecoder struct {
	scriptedCalibrationDecoder
	positions []int
}

func (*screenedCalibrationDecoder) needsEmptyCalibrationAnchor() bool { return true }

func (d *screenedCalibrationDecoder) AdvanceUncomputed(seq gpudecode.BatchSequence, pos int) error {
	d.positions = append(d.positions, pos)
	return d.scriptedCalibrationDecoder.AdvanceUncomputed(seq, pos)
}

func (d *screenedCalibrationDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	pos := active[0].Len()
	if pos >= calibrationSteps && slices.Contains(d.positions[:len(d.positions)-1], d.positions[len(d.positions)-1]) {
		d.now = d.now.Add(-5 * time.Millisecond)
	}
	return d.scriptedCalibrationDecoder.Decode(active, tokens)
}

func TestScreenedCalibrationAnchor(t *testing.T) {
	for _, drift := range []time.Duration{0, 3 * time.Millisecond} {
		t.Run(drift.String(), func(t *testing.T) {
			dec := new(screenedCalibrationDecoder)
			cfg := CalibrationConfig{Capacity: 1, Progress: func(p DecodeTiming) {
				if p.KVTokens > 512 {
					dec.drift = drift
				}
			}}
			cal, err := calibrate(t.Context(), dec, cfg, func() time.Time { return dec.now })
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(dec.positions, []int{0, 512 - calibrationMid, 16384 - calibrationMid, 0}) || dec.active != 0 {
				t.Fatalf("probe positions %v, live %d", dec.positions, dec.active)
			}
			if cal.Provisional != (drift != 0) || len(cal.Decode) != 2 || cal.Decode[0].Estimated || cal.Decode[0].Step != scriptedCalibrationTime(1, 512) {
				t.Fatalf("calibration %+v", cal)
			}
		})
	}
}

func TestScreenedCalibrationShortBudget(t *testing.T) {
	dec := new(screenedCalibrationDecoder)
	cfg := CalibrationConfig{Capacity: 1, Budget: 600 * time.Millisecond, InitialCost: FitDecodeCost(nil, float64(20*time.Millisecond), 0)}
	cal, err := calibrate(t.Context(), dec, cfg, func() time.Time { return dec.now })
	if err != nil || len(dec.positions) == 0 || dec.positions[0] != 512-calibrationMid || cal.Decode[0].Estimated || cal.Duration > cfg.Budget {
		t.Fatalf("positions %v calibration %+v, error %v", dec.positions, cal, err)
	}
}
