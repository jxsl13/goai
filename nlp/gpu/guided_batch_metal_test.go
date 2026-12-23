//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

type monitoredGuideDecoder struct {
	gpudecode.BatchedLlama
	downloads    atomic.Int32
	rowDownloads atomic.Int32
	gathered     atomic.Int32
	masks        atomic.Int32
	scored       atomic.Int32
}

type monitoredGuideLogits struct {
	*metalBatchLogits
	dec *monitoredGuideDecoder
}

func (l monitoredGuideLogits) DownloadF32(dst []float32) error {
	l.dec.downloads.Add(1)
	return l.metalBatchLogits.DownloadF32(dst)
}

func (l monitoredGuideLogits) gatherLogits(positions []uint32, dst []float32) error {
	l.dec.gathered.Add(int32(len(positions)))
	return l.metalBatchLogits.gatherLogits(positions, dst)
}

func (l monitoredGuideLogits) downloadLogitsRow(row int, dst []float32) error {
	l.dec.rowDownloads.Add(1)
	return l.metalBatchLogits.downloadLogitsRow(row, dst)
}

func (l monitoredGuideLogits) maskedArgmax(masks []uint32, out []int32) error {
	l.dec.masks.Add(1)
	return l.metalBatchLogits.maskedArgmax(masks, out)
}

func (l monitoredGuideLogits) maskedLogprobs(masks []uint32, counts []int32, capacity int, ids []int32, scores []float32) error {
	l.dec.scored.Add(1)
	return l.metalBatchLogits.maskedLogprobs(masks, counts, capacity, ids, scores)
}

func (d *monitoredGuideDecoder) Logits(seqs []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	out, err := d.BatchedLlama.Logits(seqs, tokens)
	if err != nil {
		return nil, err
	}
	return monitoredGuideLogits{out.(*metalBatchLogits), d}, nil
}

func TestMetalSchedulerGuidedGreedyStaysResident(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const slots, eos = 64, 77
	dec, err := NewBatchedMetalFromGGUF(mappedLlamaFixture(t), slots, 16)
	if err != nil {
		t.Fatal(err)
	}
	probe := &monitoredGuideDecoder{BatchedLlama: dec}
	sch, err := NewBatchScheduler(probe, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer sch.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	vocab := make([]string, 128)
	for i := range vocab {
		vocab[i] = "?"
	}
	vocab[12], vocab[19] = "a", "b"
	guide, err := nlp.NewRegexGuide("aba", vocab)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, slots)
	top := 3
	for i := 0; i < slots; i++ {
		req := BatchRequest{Prompt: []int{1}, MaxNew: 4, Options: []nlp.GenerateOption{nlp.WithEOS(eos)}}
		if i%2 == 0 {
			req.Sampler = guide.Sampler(nlp.Greedy(), eos)
		}
		if i%4 == 0 {
			req.Logprobs = &top
		}
		stream, err := sch.Submit(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			var out []int
			for {
				token, err := stream.NextToken(ctx)
				if err == io.EOF {
					break
				}
				if err != nil {
					errs <- err
					return
				}
				if i%4 == 0 {
					if len(token.Logprobs) < 2 || token.Logprobs[0].ID != token.ID || math.Abs(float64(token.Logprobs[0].Logprob)) > 1e-6 {
						errs <- fmt.Errorf("guided row %d has invalid singleton scores %v", i, token.Logprobs)
						return
					}
				} else if len(token.Logprobs) != 0 {
					errs <- fmt.Errorf("unscored row %d received scores", i)
					return
				}
				out = append(out, token.ID)
			}
			if i%2 == 0 && !slices.Equal(out, []int{12, 19, 12, eos}) {
				errs <- fmt.Errorf("guided row %d produced %v", i, out)
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if n := probe.downloads.Load(); n != 0 {
		t.Fatalf("downloaded %d full logits batches", n)
	}
	if probe.scored.Load() == 0 {
		t.Fatal("no scored device draws ran")
	}
}

type gatedGuideProbe struct {
	*monitoredGuideDecoder
	admit     <-chan struct{}
	peak      int
	slots     map[gpudecode.BatchSequence]int
	reference []chan []float32
}

func (d *gatedGuideProbe) NewSequence() gpudecode.BatchSequence {
	<-d.admit
	return d.BatchedLlama.NewSequence()
}

func (d *gatedGuideProbe) Logits(seqs []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	out, err := d.monitoredGuideDecoder.Logits(seqs, tokens)
	if err != nil {
		return nil, err
	}
	d.peak = max(d.peak, len(seqs))
	if d.slots == nil {
		if len(seqs) != len(d.reference) {
			out.Free()
			return nil, fmt.Errorf("first step has %d slots, want %d", len(seqs), len(d.reference))
		}
		d.slots = make(map[gpudecode.BatchSequence]int, len(seqs))
		for row, seq := range seqs {
			d.slots[seq] = row
		}
	}
	raw := make([]float32, out.Rows()*out.Cols())
	// Read the oracle directly so only scheduler downloads count.
	if err := out.(monitoredGuideLogits).metalBatchLogits.DownloadF32(raw); err != nil {
		out.Free()
		return nil, err
	}
	resident := false
	for row, seq := range seqs {
		d.reference[d.slots[seq]] <- raw[row*out.Cols():][:out.Cols()]
		resident = resident || d.slots[seq]%3 != 2
	}
	if !resident {
		// Other streams wait for their readers. A batch with the tested policy
		// alone has no rows to keep on the device.
		return out.(monitoredGuideLogits).metalBatchLogits, nil
	}
	return out, nil
}

type testedSamplingPolicy int

const (
	testTopP testedSamplingPolicy = iota
	testCombinedFilters
	testAdjusted
	testUnsupportedPenalty
	testTemperatureLast
	testDynamicTemperature
)

func TestMetalSchedulerMixedTopPStaysResident(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testTopP)
}

func TestMetalSchedulerMixedFiltersStayResident(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testCombinedFilters)
}

func TestMetalSchedulerMixedPenaltiesAndBiasUseSparseAdjustments(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testAdjusted)
}

func TestMetalSchedulerMixedPenaltyDownloadsOnlyUnsupportedRows(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testUnsupportedPenalty)
}

// TestMetalSchedulerTemperatureLastStaysResident checks llama.cpp's
// temperature-last order in the device draw: every token matches the seeded
// host sampler and no logits row is downloaded.
func TestMetalSchedulerTemperatureLastStaysResident(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testTemperatureLast)
}

// TestMetalSchedulerDynamicTemperatureUsesHostRows checks that dynatemp,
// which the device cannot draw, falls back to the host for its rows only.
func TestMetalSchedulerDynamicTemperatureUsesHostRows(t *testing.T) {
	testMetalSchedulerMixedSampling(t, testDynamicTemperature)
}

func testMetalSchedulerMixedSampling(t *testing.T, policy testedSamplingPolicy) {
	t.Helper()
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const slots, eos = 64, 77
	decoder, err := NewBatchedMetalFromGGUF(mappedLlamaFixture(t), slots, 16)
	if err != nil {
		t.Fatal(err)
	}
	gate := make(chan struct{})
	var release sync.Once
	probe := &gatedGuideProbe{
		monitoredGuideDecoder: &monitoredGuideDecoder{BatchedLlama: decoder},
		admit:                 gate,
		reference:             make([]chan []float32, slots),
	}
	for i := range probe.reference {
		probe.reference[i] = make(chan []float32, 4)
	}
	scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{})
	if err != nil {
		decoder.Close()
		t.Fatal(err)
	}
	defer scheduler.Close()
	defer release.Do(func() { close(gate) })
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	vocab := make([]string, 128)
	for i := range vocab {
		vocab[i] = "?"
	}
	vocab[12], vocab[19] = "a", "b"
	regex, err := nlp.NewRegexGuide("aba", vocab)
	if err != nil {
		t.Fatal(err)
	}
	newSampler := func(i int) *nlp.Sampler {
		switch policy {
		case testCombinedFilters:
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(0.8), nlp.WithTopK(12), nlp.WithTopP(0.9), nlp.WithMinP(0.13))
		case testAdjusted:
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(0.8), nlp.WithTopP(0.9),
				nlp.WithRepeatPenalty(1.12), nlp.WithFrequencyPenalty(0.17), nlp.WithPresencePenalty(0.13), nlp.WithPenaltyWindow(3))
		case testUnsupportedPenalty:
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(0.8), nlp.WithTopP(0.9), nlp.WithDRY(0.8))
		case testTemperatureLast:
			// A high temperature makes the two orders keep different sets.
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(1.7), nlp.WithTopK(40), nlp.WithTopP(0.6),
				nlp.WithMinP(0.2), nlp.WithTemperatureLast())
		case testDynamicTemperature:
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(1), nlp.WithTopP(0.9), nlp.WithDynamicTemperature(0.5, 1))
		default:
			return nlp.NewSampler(uint64(i), nlp.WithTemperature(0.8), nlp.WithTopP(0.9))
		}
	}
	top := 3
	var wg sync.WaitGroup
	fail := make(chan error, slots)
	for i := range slots {
		req := BatchRequest{
			Prompt: []int{1}, MaxNew: 4, Logprobs: &top,
			Options: []nlp.GenerateOption{nlp.WithEOS(eos)},
		}
		switch i % 3 {
		case 0:
			req.Sampler = regex.Sampler(nlp.Greedy(), eos)
		case 1:
			req.Sampler = nlp.Greedy()
		case 2:
			req.Sampler = newSampler(i)
		}
		if policy == testAdjusted {
			req.LogitBias = map[int]float32{23: 0.3, 92: -0.07}
		}
		stream, err := scheduler.Submit(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			var out []int
			ref := nlp.Greedy()
			if i%3 == 2 {
				ref = newSampler(i)
			}
			guided := []int{12, 19, 12, eos}
			for {
				token, err := stream.NextToken(ctx)
				if err == io.EOF {
					break
				}
				if err != nil {
					fail <- err
					return
				}
				var row []float32
				select {
				case row = <-probe.reference[i]:
				default:
					fail <- fmt.Errorf("missing reference for row %d step %d", i, len(out))
					return
				}
				var mask []uint32
				var wantToken int
				if i%3 == 0 {
					wantToken = guided[len(out)]
					mask = make([]uint32, (len(row)+31)/32)
					mask[wantToken/32] = 1 << (wantToken % 32)
				} else {
					logits := make([]float64, len(row))
					for j, v := range row {
						logits[j] = float64(v)
					}
					for id, bias := range req.LogitBias {
						logits[id] += float64(bias)
					}
					wantToken = ref.SampleWithHistory(logits, append([]int{1}, out...))
				}
				if token.ID != wantToken {
					fail <- fmt.Errorf("row %d step %d sampled %d, want seeded reference %d", i, len(out), token.ID, wantToken)
					return
				}
				want := batchHostLogprobs(row, mask, nil, token.ID, top)
				if len(token.Logprobs) != len(want) {
					fail <- fmt.Errorf("row %d has %d scores, want %d", i, len(token.Logprobs), len(want))
					return
				}
				for n, score := range token.Logprobs {
					if score.ID != want[n].ID || math.Abs(float64(score.Logprob-want[n].Logprob)) > 1e-5 {
						fail <- fmt.Errorf("row %d step %d score %d = %v, want %v", i, len(out), n, score, want[n])
						return
					}
				}
				out = append(out, token.ID)
			}
			if i%3 == 0 && !slices.Equal(out, guided) {
				fail <- fmt.Errorf("guided row %d produced %v", i, out)
			}
		})
	}
	release.Do(func() { close(gate) })
	wg.Wait()
	close(fail)
	for err := range fail {
		t.Error(err)
	}
	scheduler.Close()
	if probe.peak != slots {
		t.Fatalf("batch reached %d slots, want %d", probe.peak, slots)
	}
	full, partial := probe.downloads.Load(), probe.rowDownloads.Load()
	if full != 0 {
		t.Fatalf("sampling policy %d downloaded %d full logits batches", policy, full)
	}
	switch policy {
	case testUnsupportedPenalty, testDynamicTemperature:
		if partial < slots/3 || partial > 4*(slots/3) {
			t.Fatalf("unsupported sampler downloaded %d rows, expected only unsupported rows", partial)
		}
	case testAdjusted:
		// Near a rounding-sensitive cutoff only its own row needs the
		// reference. The other adjusted rows must retain sparse gathers.
		if probe.gathered.Load() == 0 || partial > slots/8 {
			t.Fatalf("adjusted sampler gathered %d scores and downloaded %d rows", probe.gathered.Load(), partial)
		}
	default:
		if partial != 0 {
			t.Fatalf("sampling policy %d downloaded %d rows", policy, partial)
		}
	}
}

func TestGenerateBatchMixedTopPStaysResident(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const slots, eos = 64, 77
	decoder, err := NewBatchedMetalFromGGUF(mappedLlamaFixture(t), slots, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer decoder.Close()
	probe := &monitoredGuideDecoder{BatchedLlama: decoder}
	vocab := make([]string, 128)
	for i := range vocab {
		vocab[i] = "?"
	}
	vocab[12], vocab[19] = "a", "b"
	regex, err := nlp.NewRegexGuide("aba", vocab)
	if err != nil {
		t.Fatal(err)
	}
	requests := make([]BatchRequest, slots)
	for i := range requests {
		request := BatchRequest{Prompt: []int{1}, MaxNew: 4, Options: []nlp.GenerateOption{nlp.WithEOS(eos)}}
		switch i % 3 {
		case 0:
			request.Sampler = regex.Sampler(nlp.Greedy(), eos)
		case 2:
			request.Sampler = nlp.NewSampler(uint64(i), nlp.WithTemperature(0.8), nlp.WithTopP(0.9))
		}
		requests[i] = request
	}
	out, err := GenerateBatch(probe, requests)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < slots; i += 3 {
		if want := []int{1, 12, 19, 12, eos}; !slices.Equal(out[i], want) {
			t.Fatalf("guided row %d produced %v, want %v", i, out[i], want)
		}
	}
	if full, partial := probe.downloads.Load(), probe.rowDownloads.Load(); full != 0 || partial != 0 {
		t.Fatalf("downloaded %d full logits batches and %d rows", full, partial)
	}
}

func TestMetalHardLogitBiasStaysResident(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	values := []float32{32, 7, 3, 5}
	buffer, err := (metal.Backend{}).NewDecodeBuffer(values)
	if err != nil {
		t.Fatal(err)
	}
	defer buffer.Release()
	probe := new(monitoredGuideDecoder)
	logits := monitoredGuideLogits{&metalBatchLogits{buf: buffer, rows: 1, cols: len(values)}, probe}
	batch := batchIteration{samplingRows: []batchSamplingRow{
		{enabled: true, logprobs: 2, bias: map[int]float32{0: float32(math.Inf(-1))}},
	}}
	picks, used, err := batch.maskedDraw(logits)
	if err != nil || !used || len(picks) != 1 || picks[0] != 1 {
		t.Fatalf("masked greedy = %v, used=%v err=%v", picks, used, err)
	}
	for _, id := range batch.scoreIDs {
		if id == 0 {
			t.Fatal("returned a top score for the excluded token")
		}
	}
	if probe.downloads.Load() != 0 || probe.rowDownloads.Load() != 0 || probe.gathered.Load() != 0 ||
		probe.scored.Load() != 1 {
		t.Fatal("hard token mask did not stay on the device")
	}
}

func BenchmarkMetalSingleRowSampling(b *testing.B) {
	benchmarkMetalSingleRow(b, nil)
}

func BenchmarkMetalSingleRowPenalties(b *testing.B) {
	history := make([]int, 64)
	for i := range history {
		history[i] = i * 151
	}
	benchmarkMetalSingleRow(b, history)
}

func benchmarkMetalSingleRow(b *testing.B, history []int) {
	if !metal.Available() {
		b.Skip("requires Metal")
	}
	for _, width := range []int{151936, 248320} {
		b.Run(fmt.Sprint(width), func(b *testing.B) {
			values := make([]float32, width)
			for i := range values {
				values[i] = float32(math.Sin(float64(i)*.07)*5 + math.Cos(float64(i)*.813)*4 + float64(i%13)*.11)
			}
			buf, err := (metal.Backend{}).NewDecodeBuffer(values)
			if err != nil {
				b.Fatal(err)
			}
			defer buf.Release()
			logits := &metalBatchLogits{buf: buf, rows: 1, cols: width}
			sp := nlp.NewSampler(123, nlp.WithTemperature(.8), nlp.WithTopK(40), nlp.WithTopP(.95), nlp.WithMinP(.05), nlp.WithTemperatureLast())
			if len(history) > 0 {
				sp.RepeatPenalty, sp.FreqPenalty, sp.TopNSigma = 1.1, .25, -1
			}
			batch := batchIteration{samplingRows: []batchSamplingRow{{enabled: true, logprobs: -1, sampler: sp, history: history}}}
			b.ReportAllocs()
			for b.Loop() {
				ids, used, err := batch.maskedDraw(logits)
				if err != nil || !used || len(ids) != 1 || ids[0] < 0 {
					b.Fatalf("draw: %v %v %v", ids, used, err)
				}
			}
		})
	}
}

func TestMetalSingleRowSampling(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	const width = 8193
	values := make([]float32, width)
	ref := make([]float64, width)
	for i := range values {
		values[i] = float32(math.Sin(float64(i)*.37)*4 + math.Cos(float64(i)*.08)*3)
		ref[i] = float64(values[i])
	}
	buf, err := (metal.Backend{}).NewDecodeBuffer(values)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	logits := &metalBatchLogits{buf: buf, rows: 1, cols: width}
	for _, last := range []bool{false, true} {
		opts := []nlp.SamplerOption{nlp.WithTemperature(.8), nlp.WithTopK(40), nlp.WithTopP(.95), nlp.WithMinP(.05)}
		if last {
			opts = append(opts, nlp.WithTemperatureLast(), nlp.WithTopNSigma(-1))
		}
		s, want := nlp.NewSampler(57, opts...), nlp.NewSampler(57, opts...)
		b := batchIteration{samplingRows: []batchSamplingRow{{enabled: true, logprobs: -1, sampler: s}}}
		for i := range 64 {
			picks, used, err := b.maskedDraw(logits)
			if err != nil || !used || len(b.maskWords) != 0 || len(picks) != 1 {
				t.Fatalf("shortlist draw %d: %v, used=%v err=%v", i, picks, used, err)
			}
			if expected := want.Sample(ref); int(picks[0]) != expected {
				t.Fatalf("temperature last %v draw %d: got %d want %d", last, i, picks[0], expected)
			}
		}
	}
	// These requests need the full row or a separate sampling policy.
	for _, row := range []batchSamplingRow{
		{enabled: true, logprobs: 0, sampler: nlp.NewSampler(1, nlp.WithTopK(40))},
		{enabled: true, logprobs: -1, sampler: nlp.NewSampler(1, nlp.WithTopP(.9)), bias: map[int]float32{2: 1}},
		{enabled: true, logprobs: -1, sampler: nlp.NewSampler(1, nlp.WithTopK(40), nlp.WithTopNSigma(2))},
		{enabled: true, logprobs: -1, sampler: nlp.NewSampler(1, nlp.WithTopK(40), nlp.WithRepeatPenalty(1.2))},
		{enabled: true, logprobs: -1, sampler: nlp.NewSampler(1, nlp.WithTopK(40), nlp.WithDynamicTemperature(.3, 1))},
	} {
		b := batchIteration{samplingRows: []batchSamplingRow{row}}
		if _, used, err := b.residentTopK(logits); used || err != nil {
			t.Fatalf("unexpected shortlist for %+v: %v", row, err)
		}
	}
	// A tie across the cutoff must fall back before advancing the RNG.
	clear(values)
	if err := buf.UploadF32(values); err != nil {
		t.Fatal(err)
	}
	sp := nlp.NewSampler(23, nlp.WithTopK(40))
	row := batchSamplingRow{enabled: true, logprobs: -1, sampler: sp}
	b := batchIteration{samplingRows: []batchSamplingRow{row}}
	if _, used, err := b.residentTopK(logits); used || err != nil {
		t.Fatalf("tie: used=%v err=%v", used, err)
	}
	if sp.DrawUniform() != nlp.NewSampler(23).DrawUniform() {
		t.Fatal("tie consumed a draw")
	}
}

func BenchmarkMetalBatchSampling(b *testing.B) {
	if !metal.Available() {
		b.Skip("requires Metal")
	}
	const width = 151936
	for _, tc := range []struct {
		rows             int
		mixed, penalties bool
	}{
		{rows: 1}, {rows: 4}, {rows: 16},
		{rows: 4, mixed: true}, {rows: 16, mixed: true},
		{rows: 1, penalties: true}, {rows: 4, penalties: true}, {rows: 16, penalties: true},
	} {
		rows := tc.rows
		name := fmt.Sprint(rows)
		if tc.mixed {
			name += "/mixed"
		}
		if tc.penalties {
			name += "/penalties"
		}
		b.Run(name, func(b *testing.B) {
			values := make([]float32, rows*width)
			for i := range values {
				values[i] = float32(math.Sin(float64(i)*.07)*5 + math.Cos(float64(i)*.813)*4 + float64(i%13)*.11)
			}
			buf, err := (metal.Backend{}).NewDecodeBuffer(values)
			if err != nil {
				b.Fatal(err)
			}
			defer buf.Release()
			logits := &metalBatchLogits{buf: buf, rows: rows, cols: width}
			batch := batchIteration{samplingRows: make([]batchSamplingRow, rows)}
			for i := range rows {
				sp := nlp.NewSampler(uint64(i), nlp.WithTemperature(.8), nlp.WithTopK(40), nlp.WithTopP(.95), nlp.WithMinP(.05), nlp.WithTemperatureLast(), nlp.WithTopNSigma(-1))
				if tc.mixed && i%2 == 0 {
					sp = nlp.Greedy()
				}
				var history []int
				if tc.penalties {
					sp.RepeatPenalty, sp.FreqPenalty, sp.PresencePenalty = 1.1, .25, .1
					history = make([]int, 64)
					for j := range history {
						history[j] = (i + j*7919) % width
					}
				}
				batch.samplingRows[i] = batchSamplingRow{enabled: true, logprobs: -1, sampler: sp, history: history}
			}
			host := make([]float32, len(values))
			scratch := make([]float64, width)
			b.ReportAllocs()
			for b.Loop() {
				_, used, err := batch.maskedDraw(logits)
				if err != nil {
					b.Fatal(err)
				}
				if !used {
					if err := logits.DownloadF32(host); err != nil {
						b.Fatal(err)
					}
					for i, r := range batch.samplingRows {
						sampleBatchRow(r.sampler, host[i*width:][:width], scratch, r.history, nil)
					}
				}
			}
		})
	}
}

func TestMetalBatchTopKDraws(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	t.Run("plain", func(t *testing.T) { checkBatchTopKDraws(t, false, false) })
	t.Run("penalties", func(t *testing.T) { checkBatchTopKDraws(t, true, false) })
	t.Run("bias", func(t *testing.T) { checkBatchTopKDraws(t, false, true) })
	t.Run("biasWithPenalties", func(t *testing.T) { checkBatchTopKDraws(t, true, true) })
}

func checkBatchTopKDraws(t *testing.T, penalties, biased bool) {
	const width = 8193
	ks := []int{1, 40, 17, 40}
	values := make([]float32, len(ks)*width)
	refs := make([][]float64, len(ks))
	samplers := make([]*nlp.Sampler, len(ks))
	b := batchIteration{samplingRows: make([]batchSamplingRow, len(ks))}
	for i, k := range ks {
		refs[i] = make([]float64, width)
		for j := range width {
			// Permute the IDs and put a three-way tie at the cutoff.
			rank := (j*31 + 73*i) % width
			if rank == k || rank == k+1 {
				rank = k - 1
			}
			v := float32(-rank) / 64
			values[i*width+j] = v
			refs[i][j] = float64(v)
		}
		opts := []nlp.SamplerOption{nlp.WithTopK(k), nlp.WithTemperature(.8), nlp.WithTopP(.95), nlp.WithMinP(.05)}
		if i%2 == 1 {
			opts = append(opts, nlp.WithTemperatureLast(), nlp.WithTopNSigma(-1))
		}
		if penalties && i != 1 {
			opts = append(opts, nlp.WithFrequencyPenalty(.25), nlp.WithPresencePenalty(.1), nlp.WithRepeatPenalty(1.1), nlp.WithPenaltyWindow(8))
		}
		samplers[i] = nlp.NewSampler(uint64(i+1), opts...)
		b.samplingRows[i] = batchSamplingRow{enabled: true, logprobs: -1, sampler: nlp.NewSampler(uint64(i+1), opts...)}
		if penalties {
			b.samplingRows[i].history = []int{-1, width, 0, 0, i}
		}
		if biased {
			// Promote a token beyond the first SIMD block and mask an early ID.
			id := 64 + i
			bias := map[int]float32{0: float32(math.Inf(-1)), id: float32(.125 - refs[i][id]), width - 1: -.5, width: 100}
			b.samplingRows[i].bias = bias
			for token, v := range bias {
				if token < width {
					refs[i][token] += float64(v)
				}
			}
		}
	}
	buf, err := (metal.Backend{}).NewDecodeBuffer(values)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	logits := &metalBatchLogits{buf: buf, rows: len(ks), cols: width}
	for step := range 64 {
		if step == 32 {
			// Mix implicit and explicit greedy rows with seeded draws.
			// Row zero has three equal maxima.
			b.samplingRows[0].sampler = nil
			b.samplingRows[2].sampler = nlp.Greedy()
			samplers[0], samplers[2] = nlp.Greedy(), nlp.Greedy()
			if penalties {
				samplers[2].FreqPenalty = -.5
				b.samplingRows[2].sampler.(*nlp.Sampler).FreqPenalty = -.5
			}
		}
		picks, used, err := b.residentTopK(logits)
		if err != nil || !used || len(picks) != len(ks) {
			t.Fatalf("step %d: used %v, error %v", step, used, err)
		}
		for i, sp := range samplers {
			row := &b.samplingRows[i]
			if want := sp.SampleWithHistory(refs[i], row.history); int(picks[i]) != want {
				t.Fatalf("step %d row %d: got %d want %d", step, i, picks[i], want)
			}
			if penalties {
				row.history = append(row.history, int(picks[i]))
			}
		}
	}
	// The last row's tie extends beyond the shortlist. No earlier row may
	// draw before the fallback path processes the batch.
	clear(values[(len(ks)-1)*width:])
	if err := buf.UploadF32(values); err != nil {
		t.Fatal(err)
	}
	if _, used, err := b.residentTopK(logits); used || err != nil {
		t.Fatalf("tie: used %v error %v", used, err)
	}
	for id, count := range b.penaltyCounts {
		if count != 0 {
			t.Fatalf("fallback left count %d for token %d", count, id)
		}
	}
	for i, r := range b.samplingRows {
		if r.sampler != nil && r.sampler.(*nlp.Sampler).DrawUniform() != samplers[i].DrawUniform() {
			t.Fatalf("fallback consumed row %d RNG", i)
		}
	}
}

func TestMetalSingleRowPenalties(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	const width = 4099
	raw := make([]float32, width)
	ref := make([]float64, width)
	for i := range raw {
		raw[i] = float32(4*math.Sin(float64(i)*.07) + 2*math.Cos(float64(i)*.813))
		ref[i] = float64(raw[i])
	}
	buf, err := (metal.Backend{}).NewDecodeBuffer(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	logits := &metalBatchLogits{buf: buf, rows: 1, cols: width}
	b := batchIteration{samplingRows: make([]batchSamplingRow, 1)}
	for _, temp := range []float64{0, .8} {
		for _, sigma := range []float64{-1, 0} {
			opts := []nlp.SamplerOption{
				nlp.WithTemperature(temp), nlp.WithTopNSigma(sigma), nlp.WithTopK(40),
				nlp.WithTopP(.95), nlp.WithMinP(.05), nlp.WithTemperatureLast(),
				nlp.WithRepeatPenalty(1.1), nlp.WithFrequencyPenalty(.17),
				nlp.WithPresencePenalty(-.12), nlp.WithPenaltyWindow(5),
			}
			sp, want := nlp.NewSampler(37, opts...), nlp.NewSampler(37, opts...)
			history := []int{1, 1, -1, 4099, 50, 50, 25}
			for step := range 64 {
				b.samplingRows[0] = batchSamplingRow{enabled: true, logprobs: -1, sampler: sp, history: history}
				ids, used, err := b.residentTopK(logits)
				expected := want.SampleWithHistory(ref, history)
				if err != nil || !used || len(ids) != 1 || int(ids[0]) != expected {
					t.Fatalf("temp %g sigma %g step %d: %v used=%v err=%v want %d", temp, sigma, step, ids, used, err, expected)
				}
				history = append(history, expected)
			}
		}
	}
	clear(raw)
	if err := buf.UploadF32(raw); err != nil {
		t.Fatal(err)
	}
	sp := nlp.NewSampler(33, nlp.WithTemperature(.8), nlp.WithTopK(4), nlp.WithRepeatPenalty(1.2))
	b.samplingRows[0] = batchSamplingRow{enabled: true, logprobs: -1, sampler: sp, history: []int{7}}
	if _, used, err := b.residentTopK(logits); used || err != nil {
		t.Fatalf("ambiguous cutoff: used=%v err=%v", used, err)
	}
	if sp.DrawUniform() != nlp.NewSampler(33).DrawUniform() {
		t.Fatal("fallback consumed a random draw")
	}
	for id, count := range b.penaltyCounts {
		if count != 0 {
			t.Fatalf("retained count %d for token %d", count, id)
		}
	}
}
