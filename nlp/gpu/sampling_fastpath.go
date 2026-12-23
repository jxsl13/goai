package gpu

import (
	"math"
	"os"

	"github.com/jxsl13/goai/nlp"
)

// deviceTopKer is implemented by a device logits buffer that can return its k highest (index, value)
// pairs selected at the device-resident boundary. CUDA computes them on the GPU; Metal scans its
// coherent Shared MTLBuffer directly on Apple Silicon and materializes only O(k) result data. Vulkan
// does not implement it, so the sampling fast-path type-asserts this and falls back to the full-vocab
// host path when it is absent. Keeping this an interface keeps decoder.go backend-neutral.
type deviceTopKer interface {
	// TopKN returns the k highest (index, value) pairs in descending value order over the FIRST n elements (n = vocab; the decode
	// logits occupy [0,n) of a buffer that may be over-allocated for prefill/batch).
	TopKN(n, k int) ([]int32, []float32, error)
}

type deviceArgmaxNer interface {
	ArgmaxN(n int) (int, error)
}

func fastGreedySampler(s nlp.TokenSampler) bool {
	sp, ok := s.(*nlp.Sampler)
	return ok && sp != nil && sp.Temperature <= 0 && !deviceTopKSamplingDisabled() &&
		!(sp.RepeatPenalty > 0 && sp.RepeatPenalty != 1) && sp.FreqPenalty == 0 &&
		sp.PresencePenalty == 0 && sp.DRYMultiplier <= 0
}

// deviceTopKIntoer is the allocation-free sibling implemented by current Metal and CUDA buffers.
// Generate retains fixed-capacity scratch and falls back to deviceTopKer for older implementations.
type deviceTopKIntoer interface {
	TopKNInto(n int, indices []int32, values []float32) error
}

// A pure top-p draw also needs full-vocabulary softmax statistics to decide
// whether the nucleus fits in the returned candidates.
type deviceTopPer interface {
	deviceTopKer
	SoftmaxStatsN(n int, temperature float64) (maxLogit, zexp float64, err error)
}

// temperatureOrderMatters reports whether sampling with the temperature last
// (or a dynamic temperature) changes sp's distribution. Device paths that
// filter the scaled distribution must then leave sp to the host or to a path
// that applies sp itself to the device's top-k candidates.
func temperatureOrderMatters(sp *nlp.Sampler) bool {
	if sp.DynaTempRange > 0 {
		return true
	}
	if !sp.TemperatureLast || sp.Temperature <= 0 || sp.Temperature == 1 {
		return false
	}
	return sp.TopP > 0 && sp.TopP < 1 || sp.MinP > 0 || sp.Typical > 0 && sp.Typical < 1 ||
		sp.Epsilon > 0 || sp.Eta > 0 || sp.XTCProbability > 0
}

func deviceTopKSamplingDisabled() bool {
	return os.Getenv("GOAI_DEVICE_TOPK_SAMPLE") == "0"
}

// fastTopKSampler requests the top-k values and one extra value to detect a
// cutoff tie. Penalties and top-n-sigma depend on the full vocabulary.
func fastTopKSampler(s nlp.TokenSampler, vocab int) (*nlp.Sampler, int) {
	sp, ok := s.(*nlp.Sampler)
	if !ok || sp == nil || deviceTopKSamplingDisabled() || vocab < 1 || sp.TopK < 1 {
		return nil, 0
	}
	if !(sp.RepeatPenalty == 0 || sp.RepeatPenalty == 1) || sp.FreqPenalty != 0 || sp.PresencePenalty != 0 || sp.DRYMultiplier != 0 || sp.TopNSigma > 0 {
		return nil, 0
	}
	k := min(sp.TopK, vocab)
	if k < vocab {
		k++
	}
	if k > 256 {
		return nil, 0
	}
	return sp, k
}

// completeTopK checks the cutoff before sampling consumes any random numbers.
// The host keeps every tie after temperature scaling. A tie with the extra
// value can therefore extend to tokens outside the device result.
type samplingScore interface{ ~float32 | ~float64 }

func completeTopK[T samplingScore](sp *nlp.Sampler, ranked []T, vocab int) bool {
	if len(ranked) == vocab {
		return true
	}
	if sp.Temperature <= 0 {
		// Greedy sampling needs all maxima to break ties in token-ID order.
		return ranked[0] > ranked[len(ranked)-1]
	}
	invT := 1 / sp.Temperature
	peak := float64(ranked[0]) * invT
	return !math.IsNaN(peak) && !math.IsInf(peak, 0) &&
		float64(ranked[sp.TopK-1])*invT > float64(ranked[len(ranked)-1])*invT
}

// toppCandidateK is the device-TopK width used to resolve a pure-top-p nucleus on-device. 64 covers a
// realistic confident-decode nucleus (typically 10–40 tokens at top-p 0.9–0.95) while keeping the O(n·K)
// cu_topk_f32 cheap — K=256 measured ~6× slower (3.1ms vs 0.5ms at 128k), erasing the win. A nucleus that
// exceeds 64 overflows to the host fallback (cheaply predicted by the C/Zexp guard before the TopK runs).
const toppCandidateK = 64

// fastTopPSampler reports (sampler, C) when s is a penalty-free PURE top-p *nlp.Sampler — TopP∈(0,1)
// with every OTHER truncation filter off (no TopK/MinP/Typical/Eta/Epsilon/TopNSigma, no penalties,
// no XTC) and Temperature>0 — so a device TopK(C) superset lets SampleTopPFromCandidates reconstruct
// the exact full-vocab nucleus and draw, avoiding the whole-vocab logits D2H + host sort per token.
// The nucleus is Z-dependent (unlike top-k), so the caller must also supply the full-vocab softmax
// stats (maxLogit, Zexp); see SampleTopPFromCandidates. Returns (nil,0) for any richer sampler →
// the flexible full-vocab host fallback. Disabled by GOAI_DEVICE_TOPK_SAMPLE=0.
func fastTopPSampler(s nlp.TokenSampler, vocab int) (*nlp.Sampler, int) {
	if deviceTopKSamplingDisabled() {
		return nil, 0
	}
	sp, ok := s.(*nlp.Sampler)
	if !ok {
		return nil, 0
	}
	// Pure top-p only: any other set-shrinking filter changes the kept set (and Typical/MinP have their
	// own Z-dependence), and penalties rewrite arbitrary logits — none are handled by the top-p nucleus
	// reconstruction, so require them all off. (Typical==1 is "off" per its field docs.)
	if sp.Temperature <= 0 || sp.TopP <= 0 || sp.TopP >= 1 {
		return nil, 0
	}
	if sp.TopK > 0 || sp.MinP != 0 || sp.Epsilon != 0 || sp.Eta != 0 || sp.TopNSigma > 0 {
		return nil, 0
	}
	if sp.Typical != 0 && sp.Typical != 1 {
		return nil, 0
	}
	if !(sp.RepeatPenalty == 0 || sp.RepeatPenalty == 1) || sp.FreqPenalty != 0 || sp.PresencePenalty != 0 || sp.DRYMultiplier != 0 {
		return nil, 0
	}
	if sp.XTCProbability != 0 || temperatureOrderMatters(sp) {
		return nil, 0
	}
	c := toppCandidateK
	if c > vocab {
		c = vocab
	}
	return sp, c
}

// sampleTopKCandidates draws exactly as the full-vocab sampler would, but over just the K device top-k
// candidates: it feeds them to sp.Sample in ASCENDING VOCAB-INDEX order so the multinomial's cumulative
// scan visits the selected tokens in the same order (and consumes the same rng) as the full-vocab path,
// then maps the chosen local index back to its vocab id. Exact for the penalty-free TopK case (K⊇top-k).
func sampleTopKCandidates(sp *nlp.Sampler, gi []int32, gv []float32) int {
	if len(gi) > 256 {
		return 0
	}
	var vals [256]float64
	return sampleTopKCandidatesInto(sp, gi, gv, vals[:len(gi)])
}

func sampleTopKCandidatesInto(sp *nlp.Sampler, gi []int32, gv []float32, vals []float64) int {
	k := len(gi)
	if len(gv) != k || len(vals) < k || k > 256 {
		return 0
	}
	// TopKN returns value-ranked pairs. The sampler's cumulative draw must instead visit them in
	// ascending vocabulary order to consume the same RNG interval as full-vocabulary sampling.
	// An in-place pair heapsort stays allocation-free without imposing insertion sort's O(K²) tail
	// at the supported K=256 ceiling.
	sortTopKCandidatesByIndex(gi, gv)
	for i := range k {
		vals[i] = float64(gv[i])
	}
	local := sp.Sample(vals[:k])
	if local < 0 || local >= k {
		local = 0 // degenerate (no positive mass) — the sampler already fell back to argmax on vals
	}
	return int(gi[local])
}

func sortTopKCandidatesByIndex[T samplingScore](indices []int32, values []T) {
	n := len(indices)
	for root := n/2 - 1; root >= 0; root-- {
		siftDownTopKCandidates(indices, values, root, n)
	}
	for end := n - 1; end > 0; end-- {
		indices[0], indices[end] = indices[end], indices[0]
		values[0], values[end] = values[end], values[0]
		siftDownTopKCandidates(indices, values, 0, end)
	}
}

func siftDownTopKCandidates[T samplingScore](indices []int32, values []T, root, end int) {
	for {
		child := root*2 + 1
		if child >= end {
			return
		}
		if child+1 < end && indices[child] < indices[child+1] {
			child++
		}
		if indices[root] >= indices[child] {
			return
		}
		indices[root], indices[child] = indices[child], indices[root]
		values[root], values[child] = values[child], values[root]
		root = child
	}
}
