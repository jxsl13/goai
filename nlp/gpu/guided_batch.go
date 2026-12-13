package gpu

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

type deviceGuidedSampler interface {
	GuidedBase() nlp.TokenSampler
	GuidedMask() []uint32
	AcceptGuidedToken(int)
}

type maskedBatchArgmax interface {
	maskedArgmax(masks []uint32, indices []int32) error
}

type maskedBatchLogprobs interface {
	maskedLogprobs(masks []uint32, counts []int32, capacity int, ids []int32, scores []float32) error
}

type maskedBatchSampler interface {
	sampleMaskedRows(masks []uint32, draws []gpudecode.MaskedSampleDraw, out []gpudecode.MaskedSampleResult) error
	downloadLogitsRow(row int, dst []float32) error
}

type batchSamplingRow struct {
	ctx      context.Context
	history  []int
	sampler  nlp.TokenSampler
	logprobs int
	enabled  bool
}

func (r batchSamplingRow) active() bool {
	return r.enabled && (r.ctx == nil || r.ctx.Err() == nil)
}

// deviceRowSampler accepts the filters the Metal draw can reproduce. Policies
// that also rewrite logits or use a different truncation rule take the host path.
func deviceRowSampler(s nlp.TokenSampler) *nlp.Sampler {
	sp, ok := s.(*nlp.Sampler)
	if !ok || deviceTopKSamplingDisabled() || !(sp.Temperature > 0) ||
		!(0 <= sp.TopP && sp.TopP <= 1) || !(0 <= sp.MinP && sp.MinP <= 1) || sp.TopK < 0 {
		return nil
	}
	if sp.Epsilon != 0 || sp.Eta != 0 || sp.TopNSigma != 0 ||
		(sp.Typical != 0 && sp.Typical != 1) || sp.XTCProbability != 0 ||
		(sp.RepeatPenalty != 0 && sp.RepeatPenalty != 1) ||
		sp.FreqPenalty != 0 || sp.PresencePenalty != 0 || sp.DRYMultiplier != 0 {
		return nil
	}
	return sp
}

func (b *batchIteration) maskedDraw(logits gpudecode.BatchLogits) ([]int32, bool, error) {
	device, ok := logits.(maskedBatchArgmax)
	if !ok {
		return nil, false, nil
	}
	rows := len(b.samplingRows)
	b.guides = slices.Grow(b.guides[:0], rows)[:rows]
	b.scoreCounts = slices.Grow(b.scoreCounts[:0], rows)[:rows]
	defer clear(b.guides)
	nucleus, _ := logits.(maskedBatchSampler)
	b.sampleDraws = b.sampleDraws[:0]
	b.sampleSamplers = b.sampleSamplers[:0]
	b.hostRows = b.hostRows[:0]
	defer func() { clear(b.sampleSamplers) }()
	scored := -1
	guided := false
	deviceRows := 0
	for i, r := range b.samplingRows {
		b.scoreCounts[i] = -1
		if !r.active() {
			continue
		}
		b.scoreCounts[i] = int32(r.logprobs)
		scored = max(scored, r.logprobs)
		base := r.sampler
		if guide, ok := base.(deviceGuidedSampler); ok {
			b.guides[i] = guide
			guided = true
			base = guide.GuidedBase()
		}
		if base == nil || fastGreedySampler(base) {
			deviceRows++
			continue
		}
		sp := deviceRowSampler(base)
		if sp == nil {
			if nucleus == nil {
				return nil, false, nil
			}
			b.hostRows = append(b.hostRows, i)
			continue
		}
		if nucleus == nil {
			return nil, false, nil
		}
		deviceRows++
		b.sampleDraws = append(b.sampleDraws, gpudecode.MaskedSampleDraw{Row: i, Temperature: sp.Temperature, TopP: sp.TopP, TopK: sp.TopK, MinP: sp.MinP})
		b.sampleSamplers = append(b.sampleSamplers, sp)
	}
	if deviceRows == 0 || !guided && scored < 0 && len(b.sampleDraws) == 0 && len(b.hostRows) == 0 {
		return nil, false, nil
	}
	b.masks = slices.Grow(b.masks[:0], rows)[:rows]
	b.maskedIDs = slices.Grow(b.maskedIDs[:0], rows)[:rows]
	defer clear(b.masks)
	for i, guide := range b.guides {
		if guide != nil {
			mask := guide.GuidedMask()
			if len(mask) != (logits.Cols()+31)/32 {
				return nil, false, nil
			}
			b.masks[i] = mask
		}
	}
	b.packMasks(logits.Cols())
	if scored >= 0 {
		device, ok := logits.(maskedBatchLogprobs)
		if !ok {
			return nil, false, nil
		}
		stride := scored + 1
		size := rows * stride
		b.scoreIDs = slices.Grow(b.scoreIDs[:0], size)[:size]
		b.scoreValues = slices.Grow(b.scoreValues[:0], size)[:size]
		if err := device.maskedLogprobs(b.maskWords, b.scoreCounts, scored, b.scoreIDs, b.scoreValues); err != nil {
			return nil, true, err
		}
		b.scoreStride = stride
		for i := range b.maskedIDs {
			b.maskedIDs[i] = b.scoreIDs[i*stride]
		}
	} else if deviceRows > len(b.sampleDraws) {
		if err := device.maskedArgmax(b.maskWords, b.maskedIDs); err != nil {
			return nil, true, err
		}
	}
	if len(b.sampleDraws) != 0 {
		if err := b.drawMaskedRows(nucleus, logits.Cols()); err != nil {
			return nil, true, err
		}
	}
	for _, row := range b.hostRows {
		if err := b.downloadSamplerRow(nucleus, row, logits.Cols()); err != nil {
			return nil, true, err
		}
		r := b.samplingRows[row]
		token := sampleBatchRow(r.sampler, b.host, b.samplerLogits, r.history)
		b.maskedIDs[row] = int32(token)
		b.guides[row] = nil // the host sampler already advanced
		if r.logprobs >= 0 && b.scoreStride > 0 && uint(token) < uint(logits.Cols()) {
			start := row * b.scoreStride
			scores := batchHostLogprobs(b.host, b.masks[row], token, r.logprobs)
			for j, score := range scores {
				b.scoreIDs[start+j], b.scoreValues[start+j] = int32(score.ID), score.Logprob
			}
			for j := len(scores); j <= r.logprobs; j++ {
				b.scoreIDs[start+j] = -1
			}
		}
	}
	for i, guide := range b.guides {
		if guide != nil && b.maskedIDs[i] >= 0 && b.samplingRows[i].active() {
			guide.AcceptGuidedToken(int(b.maskedIDs[i]))
		}
	}
	return b.maskedIDs, true, nil
}

func (b *batchIteration) drawMaskedRows(device maskedBatchSampler, width int) error {
	draws := b.sampleDraws
	b.sampleResults = slices.Grow(b.sampleResults[:0], len(draws))[:len(draws)]
	for i, sp := range b.sampleSamplers {
		draws[i].Uniform = sp.DrawUniform()
	}
	if err := device.sampleMaskedRows(b.maskWords, draws, b.sampleResults); err != nil {
		return err
	}
	for i, result := range b.sampleResults {
		draw := draws[i]
		row := draw.Row
		offset := row * b.scoreStride
		greedy := b.maskedIDs[row]
		token := result.Token
		fallback := token < 0
		if fallback {
			if err := b.downloadSamplerRow(device, row, width); err != nil {
				return err
			}
			mask := b.masks[row]
			for j, v := range b.host {
				b.samplerLogits[j] = float64(v)
				if mask != nil && mask[j/32]&(1<<(j%32)) == 0 {
					b.samplerLogits[j] = math.Inf(-1)
				}
			}
			token = int32(sampling.Categorical(b.sampleSamplers[i].Dist(b.samplerLogits), draw.Uniform))
		}
		b.maskedIDs[row] = token
		if b.scoreCounts[row] >= 0 && b.scoreStride > 0 && uint32(token) < uint32(width) {
			b.scoreIDs[offset] = token
			switch {
			case fallback:
				b.scoreValues[offset] = batchHostLogprobs(b.host, b.masks[row], int(token), 0)[0].Logprob
			case token != greedy && uint32(greedy) < uint32(width):
				b.scoreValues[offset] = float32(float64(b.scoreValues[offset]) + float64(result.Logit) - float64(result.Peak))
			}
		}
	}
	return nil
}

func (b *batchIteration) downloadSamplerRow(device maskedBatchSampler, row, width int) error {
	b.host = slices.Grow(b.host[:0], width)[:width]
	b.samplerLogits = slices.Grow(b.samplerLogits[:0], width)[:width]
	return device.downloadLogitsRow(row, b.host)
}

func (l *metalBatchLogits) sampleMaskedRows(masks []uint32, draws []gpudecode.MaskedSampleDraw, out []gpudecode.MaskedSampleResult) error {
	device, ok := l.buf.(interface {
		SampleMaskedRowsInto(int, []uint32, []gpudecode.MaskedSampleDraw, []gpudecode.MaskedSampleResult) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks masked sampling")
	}
	return device.SampleMaskedRowsInto(l.cols, masks, draws, out)
}

func (l *metalBatchLogits) downloadLogitsRow(row int, dst []float32) error {
	device, ok := l.buf.(interface {
		DownloadF32Range(int, []float32) error
	})
	if !ok || row < 0 || row >= l.rows || len(dst) != l.cols {
		return fmt.Errorf("nlp/gpu: invalid Metal logits row download")
	}
	return device.DownloadF32Range(row*l.cols, dst)
}

func (l *metalBatchLogits) maskedArgmax(masks []uint32, indices []int32) error {
	device, ok := l.buf.(interface {
		MaskedArgmaxRowsInto(int, []uint32, []int32) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks masked argmax")
	}
	return device.MaskedArgmaxRowsInto(l.cols, masks, indices)
}

func (l *metalBatchLogits) maskedLogprobs(masks []uint32, counts []int32, capacity int, ids []int32, scores []float32) error {
	device, ok := l.buf.(interface {
		MaskedLogprobsRowsInto(int, []uint32, []int32, int, []int32, []float32) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks masked logprobs")
	}
	return device.MaskedLogprobsRowsInto(l.cols, masks, counts, capacity, ids, scores)
}

func (b *batchIteration) packMasks(width int) {
	stride := (width + 31) / 32
	n := len(b.masks) * stride
	b.maskWords = slices.Grow(b.maskWords[:0], n)[:n]
	for i, mask := range b.masks {
		row := b.maskWords[i*stride:][:stride]
		if mask == nil {
			for j := range row {
				row[j] = ^uint32(0)
			}
		} else {
			copy(row, mask)
		}
	}
}

func batchHostLogprobs(row []float32, mask []uint32, token, count int) []TokenLogprob {
	allowed := func(i int) bool {
		return mask == nil || mask[i/32]&(uint32(1)<<(i%32)) != 0
	}
	peak := math.Inf(-1)
	var ranked [20]int
	top := ranked[:0]
	for id, v := range row {
		if !allowed(id) || math.IsNaN(float64(v)) {
			continue
		}
		peak = max(peak, float64(v))
		i := len(top)
		for i > 0 && v > row[top[i-1]] {
			i--
		}
		if i >= count {
			continue
		}
		top = ranked[:min(len(top)+1, count)]
		copy(top[i+1:], top[i:])
		top[i] = id
	}
	total := 0.0
	if !math.IsInf(peak, 0) {
		for id, v := range row {
			if allowed(id) && !math.IsNaN(float64(v)) {
				total += math.Exp(float64(v) - peak)
			}
		}
	}
	logMass := math.Log(total)
	logprob := func(id int) TokenLogprob {
		value := math.Inf(-1)
		if total > 0 && uint(id) < uint(len(row)) && allowed(id) && !math.IsNaN(float64(row[id])) {
			value = (float64(row[id]) - peak) - logMass
		}
		return TokenLogprob{ID: id, Logprob: float32(value)}
	}
	out := make([]TokenLogprob, 1, len(top)+1)
	out[0] = logprob(token)
	for _, id := range top {
		out = append(out, logprob(id))
	}
	return out
}
