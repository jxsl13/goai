package main

import (
	"fmt"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestOnlineAdmissionNeedsMatureMatchingBucket(t *testing.T) {
	policy := AdmissionPolicy{
		Adaptive: true, MinStreamTPS: 10, MinThroughputGain: 0.01,
		cost: gpu.FitDecodeCost([]gpu.DecodeTiming{
			{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond},
			{Streams: 2, KVTokens: 1024, Step: 50 * time.Millisecond},
		}, 0, 0),
	}
	ctrl := newOnlineAdmission(policy, 4, planningHost(32))
	next := gpu.AdmissionState{Running: 1, KVTokens: 512, CandidatePrompt: 512}
	sample := gpu.DecodeTiming{Streams: 2, KVTokens: 1024, Step: 130 * time.Millisecond}
	for range matureDecodeSamples - 1 {
		ctrl.observe(sample)
	}
	if !ctrl.admit(next) || ctrl.status().MatureBuckets != 0 {
		t.Fatal("immature observations changed the startup decision")
	}
	ctrl.observe(sample)
	if ctrl.admit(next) || ctrl.status().MatureBuckets != 1 {
		t.Fatal("the mature slow bucket did not limit admission")
	}
	otherContext := gpu.AdmissionState{Running: 1, KVTokens: 2048, CandidatePrompt: 2048}
	if !ctrl.admit(otherContext) {
		t.Fatal("an unrelated context bucket inherited the slow observation")
	}
	sample.Step = 50 * time.Millisecond
	ctrl.observe(sample)
	points := ctrl.persistentSamples()
	if len(points) != 1 || points[0].Step != 120*time.Millisecond || points[0].Samples != matureDecodeSamples {
		t.Fatalf("unexpected EWMA: %+v", points)
	}
}

func TestOnlineAdmissionThermalCapAndContendedSave(t *testing.T) {
	host := planningHost(32)
	fallback := gpu.FitDecodeCost(nil, float64(10*time.Millisecond), 0)
	ctrl := newOnlineAdmission(AdmissionPolicy{MinStreamTPS: 10, cost: fallback}, 8, host)
	sample := gpu.DecodeTiming{Streams: 1, KVTokens: 100, Step: 10 * time.Millisecond}
	for range matureDecodeSamples {
		ctrl.observe(sample)
	}
	if len(ctrl.persistentSamples()) != 1 {
		t.Fatal("quiet observations were discarded")
	}
	now := time.Now()
	hot := host
	hot.Thermal = hwprobe.ThermalSerious
	ctrl.sampleHost(hot, false, now)
	if state := ctrl.status(); state.Cap != 4 || ctrl.admit(gpu.AdmissionState{Running: 4}) {
		t.Fatalf("serious thermal pressure cap = %d", state.Cap)
	}
	hot.Thermal = hwprobe.ThermalCritical
	ctrl.sampleHost(hot, false, now)
	if state := ctrl.status(); state.Cap != 1 || !ctrl.admit(gpu.AdmissionState{}) || ctrl.admit(gpu.AdmissionState{Running: 1}) {
		t.Fatalf("critical thermal pressure cap = %d", state.Cap)
	}
	ctrl.sampleHost(host, false, now)
	if ctrl.status().Cap != 8 || !ctrl.admit(gpu.AdmissionState{Running: 4}) || len(ctrl.persistentSamples()) != 0 {
		t.Fatal("thermal recovery should restore admission without saving the contended session")
	}

	idle := newOnlineAdmission(AdmissionPolicy{cost: fallback}, 8, host)
	for range matureDecodeSamples {
		idle.observe(sample)
	}
	busy := host
	busy.GPUUtilization = 95
	idle.sampleHost(busy, false, now)
	idle.sampleHost(busy, true, now)
	if len(idle.persistentSamples()) != 1 {
		t.Fatal("in-flight or freshly completed GPU work should not count as external load")
	}
	idle.sampleHost(busy, true, now.Add(hostSampleInterval))
	if len(idle.persistentSamples()) != 0 {
		t.Fatal("sustained GPU activity while idle was saved")
	}
}

func TestServingCalibrationRestoresObservedBuckets(t *testing.T) {
	path := filepath.Join(t.TempDir(), "record.json")
	startup := &gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{
		{Streams: 1, KVTokens: 512, Step: 40 * time.Millisecond},
	}}
	observed := []decodeObservation{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond, Samples: matureDecodeSamples}}
	if err := writeCalibration(path, calibrationRecord{Calibration: startup, PoolBytes: 4 * gib}); err != nil {
		t.Fatal(err)
	}
	if err := saveServingCalibration(path, calibrationRecord{}, observed); err != nil {
		t.Fatal(err)
	}
	read, err := readCalibration(path)
	if err != nil || read == nil || read.PoolBytes != 4*gib || !reflect.DeepEqual(read.Calibration, startup) || !reflect.DeepEqual(read.Observed, observed) {
		t.Fatalf("restored record %+v, error %v", read, err)
	}
	user := settings{parallel: -1, batchSize: 512, planning: plannerSettings{observed: read.Observed}}
	plan, err := MakePlan(planningHost(32), plannerFixture(t), read.Calibration, user)
	if err != nil {
		t.Fatal(err)
	}
	if got := plan.Admission.stepTime(1, 512); got != 30*time.Millisecond {
		t.Fatalf("restored timing = %s, want 30ms", got)
	}
}

func TestOnlineAdmissionColdStart(t *testing.T) {
	policy := AdmissionPolicy{Adaptive: true, MinStreamTPS: 30, MinThroughputGain: .01,
		cost: gpu.FitDecodeCost(nil, float64(25*time.Millisecond), 0)}
	state := gpu.AdmissionState{Running: 15, KVTokens: 465, CandidatePrompt: 31, ShortestKV: 31}
	for _, tc := range []struct {
		name          string
		first, steady time.Duration
		admit         bool
	}{
		{"cold start", 511 * time.Millisecond, 25700 * time.Microsecond, true},
		{"sustained slowdown", 25 * time.Millisecond, 35 * time.Millisecond, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctrl := newOnlineAdmission(policy, 16, planningHost(32))
			var weight, step, kv float64
			for i := range matureDecodeSamples {
				d := tc.steady
				if i == 0 {
					d = tc.first
				}
				ctrl.observe(gpu.DecodeTiming{Streams: 16, KVTokens: 16 * i, Step: d})
				// Compute the weighted sums directly, independently of the online update.
				weight = weight*7/8 + 1
				step = step*7/8 + float64(d)
				kv = kv*7/8 + float64(16*i)
			}
			if got := ctrl.admit(state); got != tc.admit {
				t.Errorf("admission = %t, want %t", got, tc.admit)
			}
			points := ctrl.persistentSamples()
			if len(points) != 1 {
				t.Fatalf("observations: %+v", points)
			}
			got := points[0]
			// Integer rounding can accumulate over the effective eight-step window.
			if delta := got.Step - time.Duration(step/weight); delta < -8 || delta > 8 {
				t.Errorf("step = %s, want %s", got.Step, time.Duration(step/weight))
			}
			if delta := got.KVTokens - int(kv/weight); delta < -8 || delta > 8 {
				t.Errorf("KV tokens = %d, want %d", got.KVTokens, int(kv/weight))
			}
		})
	}
}

func TestServingCalibrationKeepsOtherSessionTimings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "record.json")
	initial := calibrationRecord{Observed: []decodeObservation{
		{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond, Samples: matureDecodeSamples},
		{Streams: 2, KVTokens: 1024, Step: 50 * time.Millisecond, Samples: matureDecodeSamples},
	}}
	if err := writeCalibration(path, initial); err != nil {
		t.Fatal(err)
	}
	policy := AdmissionPolicy{MinStreamTPS: 10, MinThroughputGain: 0.01,
		cost:     gpu.FitDecodeCost(nil, float64(30*time.Millisecond), 0),
		observed: collectDecodeObservations(initial.Observed)}
	first := newOnlineAdmission(policy, 2, planningHost(32))
	second := newOnlineAdmission(policy, 2, planningHost(32))
	state := gpu.AdmissionState{Running: 1, KVTokens: 512, CandidatePrompt: 512}
	if !second.admit(state) {
		t.Fatal("expected initial admission")
	}
	for range matureDecodeSamples {
		first.observe(gpu.DecodeTiming{Streams: 2, KVTokens: 1024, Step: 120 * time.Millisecond})
		second.observe(gpu.DecodeTiming{Streams: 1, KVTokens: 512, Step: 32 * time.Millisecond})
	}
	for _, session := range []*onlineAdmission{first, second} {
		if err := saveServingCalibration(path, initial, session.persistentSamples()); err != nil {
			t.Fatal(err)
		}
	}
	record, err := readCalibration(path)
	if err != nil {
		t.Fatal(err)
	}
	policy.observed = collectDecodeObservations(record.Observed)
	if policy.permits(state) {
		t.Fatalf("stale timing admitted a slow second stream: %+v", record.Observed)
	}
	if got := policy.stepTime(1, 512); got <= 31*time.Millisecond {
		t.Fatalf("lost single-stream update: %v", got)
	}
}

func BenchmarkOnlineCalibration(b *testing.B) {
	for _, size := range []int{8, maxPersistedDecodeBuckets} {
		policy := AdmissionPolicy{observed: make(decodeObservations)}
		for i := 1; i <= size; i++ {
			policy.observed[decodeBucketAt(i, 512)] = decodeObservation{Streams: i, KVTokens: 512, Step: 30 * time.Millisecond, Samples: matureDecodeSamples}
		}
		ctrl := newOnlineAdmission(policy, size, planningHost(32))
		timing := gpu.DecodeTiming{Streams: 1, KVTokens: 512, Step: 40 * time.Millisecond}
		ctrl.observe(timing)
		b.Run(fmt.Sprintf("Observe/%d", size), func(b *testing.B) {
			for b.Loop() {
				ctrl.observe(timing)
			}
		})
		b.Run(fmt.Sprintf("Shutdown/%d", size), func(b *testing.B) {
			for b.Loop() {
				ctrl.persistentSamples()
			}
		})
	}
}

func TestConcurrentServingCalibration(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cache", "record.json")
	const sessions = 8
	start := make(chan struct{})
	done := make(chan error, sessions)
	for i := range sessions {
		go func() {
			point := decodeObservation{Streams: i + 1, KVTokens: 512, Step: 30 * time.Millisecond, Samples: matureDecodeSamples}
			<-start
			done <- saveServingCalibration(path, calibrationRecord{}, []decodeObservation{point})
		}()
	}
	close(start)
	for range sessions {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	got, err := readCalibration(path)
	if err != nil || got == nil {
		t.Fatalf("read calibration: %v, %v", got, err)
	}
	if len(got.Observed) != sessions {
		t.Fatalf("saved %d of %d sessions", len(got.Observed), sessions)
	}
}

func TestOnlineAdmissionRetriesBlockingTiming(t *testing.T) {
	policy := AdmissionPolicy{
		Adaptive: true, MinStreamTPS: 10, MinThroughputGain: 0.01,
		cost: gpu.FitDecodeCost([]gpu.DecodeTiming{
			{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond},
			{Streams: 2, KVTokens: 1024, Step: 50 * time.Millisecond},
		}, 0, 0),
	}
	slow := gpu.DecodeTiming{Streams: 2, KVTokens: 1024, Step: 90 * time.Millisecond}
	// The stored timing comes from an earlier process.
	policy.observed = collectDecodeObservations([]decodeObservation{
		{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond, Samples: matureDecodeSamples},
		{Streams: 2, KVTokens: 1024, Step: slow.Step, Samples: matureDecodeSamples},
	})
	ctrl := newOnlineAdmission(policy, 4, planningHost(32))
	clock := time.Unix(0, 0)
	ctrl.now = func() time.Time { return clock }
	next := gpu.AdmissionState{Running: 1, KVTokens: 512, CandidatePrompt: 512}
	expect := func(want bool, when string) {
		t.Helper()
		if got := ctrl.admit(next); got != want {
			t.Fatalf("%s: admitted = %t", when, got)
		}
	}
	learn := func(step time.Duration) {
		for range matureDecodeSamples {
			ctrl.observe(gpu.DecodeTiming{Streams: 2, KVTokens: 1024, Step: step})
		}
	}
	expect(false, "first request")
	clock = clock.Add(firstDecodeRetry - 1)
	expect(false, "before the retry")
	clock = clock.Add(1)
	expect(true, "at the retry")

	// Still slow: wait twice as long.
	learn(slow.Step)
	expect(false, "slow again")
	clock = clock.Add(2*firstDecodeRetry - 1)
	expect(false, "before the second retry")
	clock = clock.Add(1)
	expect(true, "at the second retry")

	// The other program is gone. The new timing replaces the stored one.
	learn(50 * time.Millisecond)
	expect(true, "fast again")
	points := ctrl.persistentSamples()
	if len(points) != 1 || points[0].Step != 50*time.Millisecond {
		t.Fatalf("stored timings: %+v", points)
	}
	if policy.observed[decodeBucketAt(2, 1024)].Step != slow.Step {
		t.Fatal("the retry changed the shared startup timings")
	}
}

func TestOnlineAdmissionKeepsCalibratedRefusal(t *testing.T) {
	policy := AdmissionPolicy{
		Adaptive: true, MinStreamTPS: 10, MinThroughputGain: 0.01,
		cost: gpu.FitDecodeCost([]gpu.DecodeTiming{
			{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond},
			{Streams: 2, KVTokens: 1024, Step: 120 * time.Millisecond},
		}, 0, 0),
	}
	ctrl := newOnlineAdmission(policy, 4, planningHost(32))
	clock := time.Unix(0, 0)
	ctrl.now = func() time.Time { return clock }
	for range matureDecodeSamples {
		ctrl.observe(gpu.DecodeTiming{Streams: 2, KVTokens: 1024, Step: 120 * time.Millisecond})
	}
	next := gpu.AdmissionState{Running: 1, KVTokens: 512, CandidatePrompt: 512}
	for range 4 {
		if ctrl.admit(next) || ctrl.status().MatureBuckets != 1 {
			t.Fatal("a timing that matches the calibration was forgotten")
		}
		clock = clock.Add(2 * longestDecodeRetry)
	}
}
