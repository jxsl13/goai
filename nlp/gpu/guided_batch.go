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
	gatherLogits(positions []uint32, dst []float32) error
}

type batchSamplingRow struct {
	ctx      context.Context
	history  []int
	sampler  nlp.TokenSampler
	bias     map[int]float32
	logprobs int
	enabled  bool
}

func (r batchSamplingRow) active() bool {
	return r.enabled && (r.ctx == nil || r.ctx.Err() == nil)
}

// deviceRowSampler accepts the filters and sparse history adjustments Metal
// can reproduce. Other policies use the host reference.
func deviceRowSampler(s nlp.TokenSampler) *nlp.Sampler {
	sp, ok := s.(*nlp.Sampler)
	if !ok || sp == nil || deviceTopKSamplingDisabled() || math.IsNaN(sp.Temperature) ||
		!(0 <= sp.TopP && sp.TopP <= 1) || !(0 <= sp.MinP && sp.MinP <= 1) || sp.TopK < 0 {
		return nil
	}
	if sp.Epsilon != 0 || sp.Eta != 0 || sp.TopNSigma != 0 || sp.DynaTempRange > 0 ||
		(sp.Typical != 0 && sp.Typical != 1) || sp.XTCProbability != 0 ||
		!finiteSamplingPenalty(sp) || sp.DRYMultiplier != 0 {
		return nil
	}
	return sp
}

// adjustedTopKRows shares one vocabulary-sized count table across rows.
// Only the shortlisted float64 scores need to survive until all cutoffs pass.
func (b *batchIteration) adjustedTopKRows(l *metalBatchLogits, stride int) ([]int32, bool, error) {
	top, ok := l.buf.(adjustedTopKIntoer)
	if !ok {
		return nil, false, nil
	}
	size := l.rows * stride
	b.penaltyCounts = slices.Grow(b.penaltyCounts[:0], l.cols)[:l.cols]
	b.maskedIDs = slices.Grow(b.maskedIDs[:0], size)[:size]
	b.samplerLogits = slices.Grow(b.samplerLogits[:0], size)[:size]
	for i, sp := range b.sampleSamplers {
		var history []int
		if sp != nil && samplerUsesHistory(sp) {
			history = samplingHistory(b.samplingRows[i].history, sp)
		}
		for _, id := range history {
			if uint(id) < uint(l.cols) {
				b.penaltyCounts[id]++
			}
		}
		// Walk bias IDs in vocabulary order so the vector scan can skip
		// untouched blocks without reading another vocabulary-sized table.
		bias := b.samplingRows[i].bias
		b.patchOffsets = b.patchOffsets[:0]
		for id, value := range bias {
			if uint(id) < uint(l.cols) && value != 0 {
				b.patchOffsets = append(b.patchOffsets, uint32(id))
			}
		}
		slices.Sort(b.patchOffsets)
		b.patchValues = slices.Grow(b.patchValues[:0], len(b.patchOffsets))[:len(b.patchOffsets)]
		for j, id := range b.patchOffsets {
			b.patchValues[j] = bias[int(id)]
		}
		start, end := i*stride, (i+1)*stride
		used, err := selectAdjustedTopK(sp, top, i, b.penaltyCounts, b.patchOffsets, b.patchValues, b.maskedIDs[start:end], b.samplerLogits[start:end])
		for _, id := range history {
			if uint(id) < uint(l.cols) {
				b.penaltyCounts[id] = 0
			}
		}
		if err != nil || !used {
			return nil, err != nil, err
		}
	}
	for i, sp := range b.sampleSamplers {
		start, end := i*stride, (i+1)*stride
		b.maskedIDs[i] = int32(sampleAdjustedTopK(sp, b.maskedIDs[start:end], b.samplerLogits[start:end]))
	}
	return b.maskedIDs[:l.rows], true, nil
}

// residentTopK reads candidate scores from completed Metal rows. Check
// every cutoff before consuming any RNG state, since one ambiguous row
// sends the entire batch through the regular sampling path.
func (b *batchIteration) residentTopK(l *metalBatchLogits) ([]int32, bool, error) {
	top, ok := l.buf.(interface {
		TopKRowsInto(int, int, []int32, []int32, []float32) error
	})
	if !ok {
		return nil, false, nil
	}
	stride := 0
	adjusted := false
	var greedy []int32
	b.sampleSamplers = b.sampleSamplers[:0]
	defer func() { clear(b.sampleSamplers) }()
	for i, row := range b.samplingRows {
		if !row.active() || row.logprobs >= 0 || len(row.bias) > residentSamplingCapacity {
			return nil, false, nil
		}
		if len(row.bias) > 0 {
			if deviceTopKSamplingDisabled() {
				return nil, false, nil
			}
			adjusted = true
			stride = max(stride, 1)
		}
		if row.sampler == nil || fastGreedySampler(row.sampler) {
			if greedy == nil {
				b.scoreCounts = slices.Grow(b.scoreCounts[:0], l.rows)[:l.rows]
				greedy = b.scoreCounts
				clear(greedy)
			}
			greedy[i] = 1
			b.sampleSamplers = append(b.sampleSamplers, nil)
			continue
		}
		sp, k := fastTopKSampler(row.sampler, l.cols)
		if sp == nil {
			sp, ok = row.sampler.(*nlp.Sampler)
			if !ok || sp == nil || len(row.history) == 0 || !samplerUsesHistory(sp) ||
				deviceTopKSamplingDisabled() || !finiteSamplingPenalty(sp) || sp.DRYMultiplier != 0 || math.IsNaN(sp.Temperature) {
				return nil, false, nil
			}
			adjusted = true
			k = 1
			if sp.Temperature > 0 {
				if sp.TopK < 1 || sp.TopK >= min(l.cols, residentSamplingCapacity) || !(sp.TopNSigma <= 0) {
					return nil, false, nil
				}
				k = sp.TopK + 1
			}
		} else if !(sp.Temperature > 0) || sp.TopK >= l.cols {
			return nil, false, nil
		}
		if sp.Temperature > 0 && (sp.DynaTempRange > 0 || sp.XTCProbability != 0 ||
			sp.Epsilon != 0 || sp.Eta != 0 || (sp.Typical != 0 && sp.Typical != 1)) {
			return nil, false, nil
		}
		stride = max(stride, k)
		b.sampleSamplers = append(b.sampleSamplers, sp)
	}
	if stride == 0 {
		return nil, false, nil
	}
	// Quantized rows often have a few equal scores at rank k. Keep
	// extra candidates so one small tie need not stall the whole batch.
	if l.rows > 1 && stride > 1 {
		stride = min(stride+7, residentSamplingCapacity, l.cols)
	}
	if adjusted {
		return b.adjustedTopKRows(l, stride)
	}
	stride = min(stride, 256)
	size := l.rows * stride
	b.maskedIDs = slices.Grow(b.maskedIDs[:0], size)[:size]
	b.host = slices.Grow(b.host[:0], size)[:size]
	if err := top.TopKRowsInto(l.cols, stride, greedy, b.maskedIDs, b.host); err != nil {
		return nil, true, err
	}
	for i, sp := range b.sampleSamplers {
		if sp != nil && !completeTopK(sp, b.host[i*stride:][:stride], l.cols) {
			return nil, false, nil
		}
	}
	// Compact picks into the consumed prefix of the candidate ID buffer.
	for i, sp := range b.sampleSamplers {
		start, end := i*stride, (i+1)*stride
		if sp == nil {
			b.maskedIDs[i] = b.maskedIDs[start]
			continue
		}
		b.maskedIDs[i] = int32(sampleTopKCandidates(sp, b.maskedIDs[start:end], b.host[start:end]))
	}
	b.maskedIDs = b.maskedIDs[:l.rows]
	return b.maskedIDs, true, nil
}

func (b *batchIteration) maskedDraw(logits gpudecode.BatchLogits) ([]int32, bool, error) {
	if l, ok := logits.(*metalBatchLogits); ok && l.rows > 0 && len(b.samplingRows) == l.rows {
		if picks, used, err := b.residentTopK(l); used {
			return picks, true, err
		}
	}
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
	masked := false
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
			masked = true
			base = guide.GuidedBase()
		}
		adjusted := false
		for id, bias := range r.bias {
			if uint(id) >= uint(logits.Cols()) || bias == 0 {
				continue
			}
			if hardLogitMask(bias) {
				masked = true
			} else {
				adjusted = true
			}
		}
		if !adjusted && (base == nil || fastGreedySampler(base)) {
			deviceRows++
			continue
		}
		sp := deviceRowSampler(base)
		if base != nil && sp == nil || deviceTopKSamplingDisabled() {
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
		draw := gpudecode.MaskedSampleDraw{Row: i}
		if sp != nil {
			draw.Temperature, draw.TopP, draw.TopK, draw.MinP = max(0, sp.Temperature), sp.TopP, sp.TopK, sp.MinP
			draw.TemperatureLast = sp.TemperatureLast
		}
		b.sampleDraws = append(b.sampleDraws, draw)
		b.sampleSamplers = append(b.sampleSamplers, sp)
	}
	if deviceRows == 0 || !masked && scored < 0 && len(b.sampleDraws) == 0 && len(b.hostRows) == 0 {
		return nil, false, nil
	}
	b.masks = slices.Grow(b.masks[:0], rows)[:rows]
	b.maskedIDs = slices.Grow(b.maskedIDs[:0], rows)[:rows]
	defer clear(b.masks)
	if l, ok := logits.(*metalBatchLogits); ok && rows == 1 && scored < 0 && len(b.hostRows) == 0 && len(b.sampleDraws) == 0 {
		if picked, err := b.probeGuidedGreedy(l); picked || err != nil {
			return b.maskedIDs, true, err
		}
	}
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
		token := sampleBatchRow(r.sampler, b.host, b.samplerLogits, r.history, r.bias)
		b.maskedIDs[row] = int32(token)
		b.guides[row] = nil // the host sampler already advanced
		if r.logprobs >= 0 && b.scoreStride > 0 && uint(token) < uint(logits.Cols()) {
			start := row * b.scoreStride
			scores := batchHostLogprobs(b.host, b.packedMask(row, logits.Cols()), nil, token, r.logprobs)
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

// prepareGuidedMasks builds the masks for the next sampled tokens while the
// model runs. The last token already fixed each grammar's state.
func (b *batchIteration) prepareGuidedMasks(solo bool) {
	for i, rows := range [...][]*scheduledBatchRequest{b.ready, b.prefill} {
		alone := solo || i == 0 && len(rows) == 1
		for _, r := range rows {
			guide, ok := r.sampler.(interface {
				PrepareGuidedMask()
				GuidedBase() nlp.TokenSampler
			})
			if !ok || r.ctx.Err() != nil || alone && r.probesGuide(guide.GuidedBase()) {
				continue
			}
			guide.PrepareGuidedMask()
		}
	}
}

// probesGuide reports whether [batchIteration.probeGuidedGreedy] can serve r
// alone, which usually needs no mask at all.
func (r *scheduledBatchRequest) probesGuide(base nlp.TokenSampler) bool {
	if r.logprobs >= 0 || base != nil && !fastGreedySampler(base) {
		return false
	}
	for _, bias := range r.logitBias {
		if bias != 0 && !hardLogitMask(bias) {
			return false
		}
	}
	return true
}

// A single greedy request can accept the first legal token in score order.
// If the shortlist contains no legal candidate, use the complete mask.
func (b *batchIteration) probeGuidedGreedy(l *metalBatchLogits) (bool, error) {
	guide, ok := b.guides[0].(interface {
		CanProbeGuidedToken(int) bool
		TryAcceptGuidedToken(int) bool
	})
	if !ok || !guide.CanProbeGuidedToken(l.cols) {
		return false, nil
	}
	top, ok := l.buf.(interface {
		TopKRowsInto(int, int, []int32, []int32, []float32) error
	})
	if !ok {
		return false, nil
	}
	n := min(32, l.cols)
	ids := slices.Grow(b.maskedIDs[:0], n)[:n]
	b.maskedIDs = ids[:1]
	b.host = slices.Grow(b.host[:0], n)[:n]
	if err := top.TopKRowsInto(l.cols, n, nil, ids, b.host); err != nil {
		return false, err
	}
	r := b.samplingRows[0]
	for i, id := range ids {
		if math.IsNaN(float64(b.host[i])) || math.IsInf(float64(b.host[i]), -1) {
			break
		}
		if !hardLogitMask(r.bias[int(id)]) && r.active() && guide.TryAcceptGuidedToken(int(id)) {
			b.maskedIDs[0] = id
			return true, nil
		}
	}
	return false, nil
}

func (b *batchIteration) drawMaskedRows(device maskedBatchSampler, width int) error {
	draws := b.sampleDraws
	b.sampleResults = slices.Grow(b.sampleResults[:0], len(draws))[:len(draws)]
	if err := b.prepareSamplePatches(device, width); err != nil {
		return err
	}
	for i, sp := range b.sampleSamplers {
		if draws[i].Temperature > 0 {
			draws[i].Uniform = sp.DrawUniform()
		}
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
			r := b.samplingRows[row]
			for id, bias := range r.bias {
				if uint(id) < uint(width) {
					if hardLogitMask(bias) {
						b.samplerLogits[id] = math.Inf(-1)
					} else {
						b.samplerLogits[id] += float64(bias)
					}
				}
			}
			sp := b.sampleSamplers[i]
			if sp != nil && samplerUsesHistory(sp) {
				nlp.ApplyPenalties(b.samplerLogits, samplingHistory(r.history, sp), sp.RepeatPenalty, sp.FreqPenalty, sp.PresencePenalty)
			}
			if draw.Temperature > 0 {
				token = int32(sampling.Categorical(sp.Dist(b.samplerLogits), draw.Uniform))
			} else {
				token = int32(sampling.Argmax(b.samplerLogits))
			}
		}
		b.maskedIDs[row] = token
		if b.scoreCounts[row] >= 0 && b.scoreStride > 0 && uint32(token) < uint32(width) {
			b.scoreIDs[offset] = token
			switch {
			case fallback:
				b.scoreValues[offset] = batchHostLogprobs(b.host, b.packedMask(row, width), nil, int(token), 0)[0].Logprob
			case token != greedy && uint32(greedy) < uint32(width):
				b.scoreValues[offset] = float32(float64(b.scoreValues[offset]) + float64(result.Logit) - float64(result.Peak))
			}
		}
	}
	return nil
}

func samplingHistory(history []int, sp *nlp.Sampler) []int {
	if n := sp.PenaltyLastN; n > 0 && len(history) > n {
		return history[len(history)-n:]
	}
	return history
}

func (b *batchIteration) prepareSamplePatches(device maskedBatchSampler, width int) error {
	b.patchOffsets, b.patchCounts = b.patchOffsets[:0], b.patchCounts[:0]
	b.patchEnds = slices.Grow(b.patchEnds[:0], len(b.sampleDraws))[:len(b.sampleDraws)]
	for i, draw := range b.sampleDraws {
		r := b.samplingRows[draw.Row]
		sp := b.sampleSamplers[i]
		var history []int
		if sp != nil && samplerUsesHistory(sp) {
			history = samplingHistory(r.history, sp)
		}
		if len(history)+len(r.bias) > 0 {
			if b.historyCounts == nil {
				b.historyCounts = make(map[int]int32)
			}
			clear(b.historyCounts)
			for _, id := range history {
				if uint(id) < uint(width) {
					b.historyCounts[id]++
				}
			}
			for id, bias := range r.bias {
				if bias != 0 && uint(id) < uint(width) {
					b.historyCounts[id] += 0
				}
			}
			b.patchIDs = b.patchIDs[:0]
			for id := range b.historyCounts {
				mask := b.packedMask(draw.Row, width)
				if mask == nil || mask[id/32]&(1<<(id%32)) != 0 {
					b.patchIDs = append(b.patchIDs, id)
				}
			}
			slices.Sort(b.patchIDs)
			for _, id := range b.patchIDs {
				b.patchOffsets = append(b.patchOffsets, uint32(draw.Row*width+id))
				b.patchCounts = append(b.patchCounts, b.historyCounts[id])
			}
		}
		b.patchEnds[i] = len(b.patchOffsets)
	}
	size := len(b.patchOffsets)
	if size == 0 {
		return nil
	}
	b.patchValues = slices.Grow(b.patchValues[:0], size)[:size]
	b.patches = slices.Grow(b.patches[:0], size)[:size]
	if err := device.gatherLogits(b.patchOffsets, b.patchValues); err != nil {
		return err
	}
	start := 0
	for i, end := range b.patchEnds {
		draw := &b.sampleDraws[i]
		r := b.samplingRows[draw.Row]
		sp := b.sampleSamplers[i]
		for j := start; j < end; j++ {
			id := int(b.patchOffsets[j]) % width
			value := float64(b.patchValues[j]) + float64(r.bias[id])
			if b.patchCounts[j] != 0 && sp != nil {
				value = sampling.PenalizeLogit(value, b.patchCounts[j], sp.RepeatPenalty, sp.FreqPenalty, sp.PresencePenalty)
			}
			b.patches[j] = gpudecode.LogitPatch{ID: id, Score: value}
		}
		draw.Patches = b.patches[start:end]
		start = end
	}
	return nil
}

func (l *metalBatchLogits) gatherLogits(positions []uint32, dst []float32) error {
	device, ok := l.buf.(interface {
		GatherF32Into([]uint32, []float32) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal logits buffer lacks sparse gather")
	}
	return device.GatherF32Into(positions, dst)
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
		for id, bias := range b.samplingRows[i].bias {
			if uint(id) < uint(width) && hardLogitMask(bias) {
				row[id/32] &^= uint32(1) << (id % 32)
			}
		}
	}
}

func (b *batchIteration) packedMask(row, width int) []uint32 {
	stride := (width + 31) / 32
	return b.maskWords[row*stride:][:stride]
}

func batchHostLogprobs(row []float32, mask []uint32, bias map[int]float32, token, count int) []TokenLogprob {
	allowed := func(i int) bool {
		return (mask == nil || mask[i/32]&(uint32(1)<<(i%32)) != 0) && !hardLogitMask(bias[i])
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
