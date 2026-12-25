package main

import (
	"cmp"
	"context"
	"maps"
	"math"
	"math/bits"
	"slices"
	"sync"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

const (
	matureDecodeSamples       = 32
	maxPersistedDecodeBuckets = 256
	hostSampleInterval        = 2 * time.Second
	firstDecodeRetry          = 30 * time.Second
	longestDecodeRetry        = time.Hour
)

type decodeBucket struct {
	streams int
	context int
}

func decodeBucketAt(streams, liveKV int) decodeBucket {
	// Keep adjacent decode widths distinct so a fast narrower batch cannot
	// make the next admission look cheaper. Bucket total KV geometrically.
	return decodeBucket{streams: streams, context: bits.Len(uint(liveKV / 512))}
}

type decodeObservation struct {
	Streams  int
	KVTokens int
	Step     time.Duration
	Samples  int
}

type decodeObservations map[decodeBucket]decodeObservation

func collectDecodeObservations(samples []decodeObservation) decodeObservations {
	out := make(decodeObservations, len(samples))
	for _, sample := range samples {
		out[decodeBucketAt(sample.Streams, sample.KVTokens)] = sample
	}
	return out
}

// Normalize the exponential weights over the samples actually seen. Starting
// with a full window would give the first (often cold) step eight times the
// weight of a normal observation. Index by the number of prior samples.
var warmupWeights = func() [matureDecodeSamples]float64 {
	var weights [matureDecodeSamples]float64
	var total float64
	for i := range weights {
		total = total*7/8 + 1
		weights[i] = 1 / total
	}
	return weights
}()

func (o decodeObservations) observe(timing gpu.DecodeTiming) {
	bucket := decodeBucketAt(timing.Streams, timing.KVTokens)
	point := o[bucket]
	if point.Samples == 0 {
		point.Streams, point.KVTokens, point.Step = timing.Streams, timing.KVTokens, timing.Step
	} else if point.Samples < matureDecodeSamples {
		weight := warmupWeights[point.Samples]
		point.KVTokens += int(float64(timing.KVTokens-point.KVTokens) * weight)
		point.Step += time.Duration(float64(timing.Step-point.Step) * weight)
	} else {
		// Track the typical context of the observed steps for the slope correction.
		point.KVTokens += (timing.KVTokens - point.KVTokens) / 8
		point.Step += (timing.Step - point.Step) / 8
	}
	point.Samples = min(matureDecodeSamples, point.Samples+1)
	o[bucket] = point
}

func (o decodeObservations) stepTime(cost gpu.DecodeCost, streams, liveKV int) time.Duration {
	base := cost.StepTime(streams, liveKV)
	sample := o[decodeBucketAt(streams, liveKV)]
	if sample.Samples < matureDecodeSamples {
		return base
	}
	return sample.atContext(cost, base)
}

func (o decodeObservations) transition(cost gpu.DecodeCost, streams, liveKV, candidatePrompt int) (now, next time.Duration) {
	nextKV := liveKV + candidatePrompt
	now, next = cost.StepTime(streams, liveKV), cost.StepTime(streams+1, nextKV)
	delta := next - now
	current := o[decodeBucketAt(streams, liveKV)]
	candidate := o[decodeBucketAt(streams+1, nextKV)]
	currentMeasured, candidateMeasured := current.Samples >= matureDecodeSamples, candidate.Samples >= matureDecodeSamples
	if currentMeasured {
		now = current.atContext(cost, now)
	}
	if candidateMeasured {
		next = candidate.atContext(cost, next)
	}
	// Compare adjacent widths in the same timing regime. An observed
	// level shift at only one width should not be charged as the cost of
	// adding a stream. Preserve the calibrated width and KV cost delta.
	switch {
	case currentMeasured && !candidateMeasured:
		next = now + min(time.Duration(math.MaxInt64)-now, delta)
	case !currentMeasured && candidateMeasured:
		now = max(time.Nanosecond, next-delta)
	}
	return now, next
}

func (s decodeObservation) atContext(cost gpu.DecodeCost, base time.Duration) time.Duration {
	// Retain the calibrated KV slope inside the measured context bucket.
	reference := cost.StepTime(s.Streams, s.KVTokens)
	if base < reference {
		return max(time.Nanosecond, s.Step-(reference-base))
	}
	return s.Step + min(time.Duration(math.MaxInt64)-s.Step, base-reference)
}

type onlineAdmission struct {
	mu            sync.Mutex
	policy        AdmissionPolicy
	observed      decodeObservations
	host          hwprobe.Host
	capacity, cap int
	canPersist    bool
	idleSince     time.Time
	retries       map[decodeBucket]decodeRetry
	now           func() time.Time
}

// decodeRetry schedules a new look at a timing that blocks admission.
type decodeRetry struct {
	due  time.Time
	wait time.Duration
}

func newOnlineAdmission(p AdmissionPolicy, capacity int, host hwprobe.Host) *onlineAdmission {
	o := &onlineAdmission{policy: p, observed: maps.Clone(p.observed), host: host, capacity: capacity,
		retries: make(map[decodeBucket]decodeRetry), now: time.Now}
	if o.observed == nil {
		o.observed = make(decodeObservations)
	}
	o.canPersist = host.GPUUtilization >= 0 && host.GPUUtilization <= 10
	o.sampleHost(host, false, time.Now())
	return o
}

func (o *onlineAdmission) admit(state gpu.AdmissionState) bool {
	o.mu.Lock()
	defer o.mu.Unlock()
	if state.Running >= o.cap {
		return false
	}
	return o.policy.permitsWith(state, o.observed) || o.retry(state)
}

// retry forgets a timing that has blocked admission for a while although the
// calibration would admit the request. The batch never reaches a width that it
// refuses, so a timing taken while another program used the GPU would
// otherwise stay forever, also across restarts. A timing that turns out slow
// again blocks for twice as long.
func (o *onlineAdmission) retry(state gpu.AdmissionState) bool {
	bucket := decodeBucketAt(state.Running+1, state.KVTokens+state.CandidatePrompt)
	sample := o.observed[bucket]
	if sample.Samples < matureDecodeSamples {
		return false
	}
	delete(o.observed, bucket)
	if !o.policy.permitsWith(state, o.observed) {
		o.observed[bucket] = sample
		return false
	}
	next, now := o.retries[bucket], o.now()
	if next.due.IsZero() {
		next.wait = min(longestDecodeRetry, max(firstDecodeRetry, 2*next.wait))
		next.due = now.Add(next.wait)
	}
	if now.Before(next.due) {
		o.observed[bucket] = sample
		o.retries[bucket] = next
		return false
	}
	o.retries[bucket] = decodeRetry{wait: next.wait}
	return true
}

func (o *onlineAdmission) observe(timing gpu.DecodeTiming) {
	if timing.Step <= 0 {
		return
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	o.observed.observe(timing)
}

func (o *onlineAdmission) sampleHost(sample hwprobe.Host, idle bool, now time.Time) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.cap = o.capacity
	switch {
	case sample.Thermal >= hwprobe.ThermalCritical:
		o.cap = 1
	case sample.Thermal >= hwprobe.ThermalSerious:
		o.cap = max(1, o.capacity/2)
	}
	if !idle {
		o.idleSince = time.Time{}
	} else if o.idleSince.IsZero() {
		o.idleSince = now
	}
	// Utilization during active serving includes our own command buffers.
	// Judge background load only after a full idle sampling interval.
	idleBusy := idle && now.Sub(o.idleSince) >= hostSampleInterval && sample.GPUUtilization > 10
	if idleBusy || sample.Thermal >= hwprobe.ThermalSerious || sample.GPUUtilization < 0 ||
		sample.OnBattery != o.host.OnBattery || sample.LowPower != o.host.LowPower ||
		sample.GPUName != o.host.GPUName || sample.GPUCores != o.host.GPUCores || sample.OSVersion != o.host.OSVersion {
		o.canPersist = false
	}
}

func (o *onlineAdmission) monitor(ctx context.Context, scheduler *gpu.BatchScheduler) {
	ticker := time.NewTicker(hostSampleInterval)
	defer ticker.Stop()
	previous := scheduler.Metrics()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-ticker.C:
			before := scheduler.Metrics()
			host, err := hwprobe.Probe()
			if err != nil {
				o.preventSave()
				continue
			}
			after := scheduler.Metrics()
			idle := batchWasIdle(previous, before) && batchWasIdle(before, after)
			o.sampleHost(host, idle, now)
			previous = after
		}
	}
}

func batchWasIdle(before, after gpu.BatchMetrics) bool {
	return before.Running == 0 && after.Running == 0 && before.Generated == after.Generated &&
		before.PrefillTokens == after.PrefillTokens
}
func (o *onlineAdmission) preventSave() {
	o.mu.Lock()
	o.canPersist = false
	o.mu.Unlock()
}

func (o *onlineAdmission) persistentSamples() []decodeObservation {
	o.mu.Lock()
	defer o.mu.Unlock()
	if !o.canPersist {
		return nil
	}
	// Another server may have saved newer timings since startup.
	// Only merge buckets this session changed. Sort and cap after merging.
	var changed []decodeObservation
	for bucket, point := range o.observed {
		if point.Samples >= matureDecodeSamples && point != o.policy.observed[bucket] {
			changed = append(changed, point)
		}
	}
	return changed
}

func (o decodeObservations) matureSamples() []decodeObservation {
	observed := make([]decodeObservation, 0, len(o))
	for _, point := range o {
		if point.Samples >= matureDecodeSamples {
			observed = append(observed, point)
		}
	}
	slices.SortFunc(observed, func(a, b decodeObservation) int {
		if order := cmp.Compare(a.Streams, b.Streams); order != 0 {
			return order
		}
		return cmp.Compare(a.KVTokens, b.KVTokens)
	})
	return observed[:min(len(observed), maxPersistedDecodeBuckets)]
}

type admissionStatus struct {
	Cap           int `json:"effective_admission_cap"`
	MatureBuckets int `json:"mature_decode_buckets"`
}

func (o *onlineAdmission) status() admissionStatus {
	o.mu.Lock()
	defer o.mu.Unlock()
	state := admissionStatus{Cap: o.cap}
	for _, point := range o.observed {
		if point.Samples >= matureDecodeSamples {
			state.MatureBuckets++
		}
	}
	return state
}
