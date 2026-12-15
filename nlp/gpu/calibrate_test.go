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
	grid := calibrationGrid(16, dec.Ctx())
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
		load  int
		want  bool
	}{
		{name: "quiet"},
		{name: "anchor drift mutation", drift: time.Millisecond, want: true},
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
				GPUUtilization: func() int { return tc.load },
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
