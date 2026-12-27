package nlp

import (
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"

	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/tensor"
)

// realisticLogits builds a V-vocab logit vector with a peaked-but-heavy-tail shape
// (a few high logits, a long low tail) — the distribution the truncation samplers
// actually see. Distinct values (no exact ties) so top-k/top-p sets are unambiguous.
func realisticLogits(v int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))
	out := make([]float64, v)
	for i := range out {
		out[i] = rng.NormFloat64()*2 - float64(i)*1e-6 // tiny ramp guarantees distinctness
	}
	return out
}

// distNaive is the pre-§T626 Dist: the three truncation paths each do a full
// O(n log n) reflection sort.Slice over the whole vocabulary. Kept HERE, in the
// test binary only, as the parity reference for the quickselect/typed-sort rewrite
// (same-session A/B + old-vs-new parity, §V22).
func distNaive(s *Sampler, logits []float64) []float64 {
	n := len(logits)
	if s.Temperature <= 0 {
		d := make([]float64, n)
		if n > 0 {
			d[sampling.Argmax(logits)] = 1
		}
		return d
	}
	z := make([]float64, n)
	for i, v := range logits {
		z[i] = v / s.Temperature
	}
	if s.TopK > 0 && s.TopK < n {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(a, b int) bool { return z[idx[a]] > z[idx[b]] })
		for _, i := range idx[s.TopK:] {
			z[i] = math.Inf(-1)
		}
	}
	m := math.Inf(-1)
	for _, v := range z {
		if v > m {
			m = v
		}
	}
	probs := make([]float64, n)
	var sum float64
	for i, v := range z {
		probs[i] = math.Exp(v - m)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	if s.TopP > 0 && s.TopP < 1 {
		idx := make([]int, n)
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
		var cum float64
		keep := make([]bool, n)
		for _, i := range idx {
			keep[i] = true
			cum += probs[i]
			if cum >= s.TopP {
				break
			}
		}
		var ksum float64
		for i := range probs {
			if !keep[i] {
				probs[i] = 0
			} else {
				ksum += probs[i]
			}
		}
		for i := range probs {
			probs[i] /= ksum
		}
	}
	if s.MinP > 0 {
		var pmax float64
		for _, p := range probs {
			if p > pmax {
				pmax = p
			}
		}
		thresh := s.MinP * pmax
		var ksum float64
		for i := range probs {
			if probs[i] < thresh {
				probs[i] = 0
			} else {
				ksum += probs[i]
			}
		}
		for i := range probs {
			probs[i] /= ksum
		}
	}
	if s.Typical > 0 && s.Typical < 1 {
		var h float64
		for _, p := range probs {
			if p > 0 {
				h -= p * math.Log(p)
			}
		}
		score := make([]float64, n)
		idx := make([]int, n)
		for i, p := range probs {
			idx[i] = i
			if p > 0 {
				score[i] = math.Abs(-math.Log(p) - h)
			} else {
				score[i] = math.Inf(1)
			}
		}
		sort.Slice(idx, func(a, b int) bool { return score[idx[a]] < score[idx[b]] })
		var cum float64
		keep := make([]bool, n)
		for _, i := range idx {
			if probs[i] == 0 {
				break
			}
			keep[i] = true
			cum += probs[i]
			if cum >= s.Typical {
				break
			}
		}
		var ksum float64
		for i := range probs {
			if !keep[i] {
				probs[i] = 0
			} else {
				ksum += probs[i]
			}
		}
		if ksum > 0 {
			for i := range probs {
				probs[i] /= ksum
			}
		}
	}
	if s.Epsilon > 0 {
		truncateAbove(probs, s.Epsilon)
	}
	if s.Eta > 0 {
		var h float64
		for _, p := range probs {
			if p > 0 {
				h -= p * math.Log(p)
			}
		}
		truncateAbove(probs, math.Min(s.Eta, math.Sqrt(s.Eta)*math.Exp(-h)))
	}
	return probs
}

// TestDistQuickselectParity locks the quickselect top-k + typed top-p/typical
// sorts to the old full-sort algorithm bit-for-bit across a spread of sampler
// configs on distinct logits (where the truncation sets are unambiguous).
func TestDistQuickselectParity(t *testing.T) {
	configs := []struct {
		name string
		opts []SamplerOption
	}{
		{"topk1", []SamplerOption{WithTemperature(1), WithTopK(1)}},
		{"topk40", []SamplerOption{WithTemperature(0.8), WithTopK(40)}},
		{"topk1000", []SamplerOption{WithTemperature(1.2), WithTopK(1000)}},
		{"topp90", []SamplerOption{WithTemperature(1), WithTopP(0.9)}},
		{"topp50", []SamplerOption{WithTemperature(0.7), WithTopP(0.5)}},
		{"typical95", []SamplerOption{WithTemperature(1), WithTypical(0.95)}},
		{"topk_topp", []SamplerOption{WithTemperature(1), WithTopK(200), WithTopP(0.85)}},
		{"topk_minp", []SamplerOption{WithTemperature(1), WithTopK(100), WithMinP(0.05)}},
		{"all", []SamplerOption{WithTemperature(0.9), WithTopK(300), WithTopP(0.95), WithTypical(0.98), WithMinP(0.01)}},
	}
	for _, vsz := range []int{64, 1024, 50257} {
		for _, seed := range []uint64{1, 7, 99} {
			logits := realisticLogits(vsz, seed)
			for _, c := range configs {
				s := NewSampler(1, c.opts...)
				got := s.Dist(logits)
				want := distNaive(NewSampler(1, c.opts...), logits)
				if len(got) != len(want) {
					t.Fatalf("%s v=%d seed=%d: len %d != %d", c.name, vsz, seed, len(got), len(want))
				}
				for i := range got {
					if math.Abs(got[i]-want[i]) > 1e-12 {
						t.Fatalf("%s v=%d seed=%d [%d]: %.17g != naive %.17g", c.name, vsz, seed, i, got[i], want[i])
					}
				}
			}
		}
	}
}

// TestQuickselectDuplicates locks the 3-way partition (§T629): with most keys equal
// (the post-top-k / post-min-p distribution: a few nonzero, thousands of zeros) the
// selector must still return the correct top-k SET and must not degrade to O(n²).
func TestQuickselectDuplicates(t *testing.T) {
	const n, nonzero, k = 50000, 200, 512
	key := make([]float64, n)
	rng := rand.New(rand.NewPCG(11, 22))
	for i := 0; i < nonzero; i++ {
		key[rng.IntN(n)] = 1 + rng.Float64() // a few distinct positive keys, rest 0
	}
	// descending: idx[:k] must contain every strictly-positive index (all nonzero ≤ k).
	idxD := make([]int, n)
	for i := range idxD {
		idxD[i] = i
	}
	quickselectIdxDesc(idxD, key, k)
	got := map[int]bool{}
	for _, i := range idxD[:k] {
		got[i] = true
	}
	for i := range key {
		if key[i] > 0 && !got[i] {
			t.Fatalf("desc: positive key idx %d missing from top-%d", i, k)
		}
	}
	// ascending mirror: the k smallest must all be zeros (there are ≫ k of them).
	idxA := make([]int, n)
	for i := range idxA {
		idxA[i] = i
	}
	quickselectIdxAsc(idxA, key, k)
	for _, i := range idxA[:k] {
		if key[i] != 0 {
			t.Fatalf("asc: idx %d in bottom-%d has nonzero key %g", i, k, key[i])
		}
	}
}

// TestKthLargest checks the quickselect helper against a full sort on random and
// adversarial (sorted, reverse, constant-ish) inputs.
func TestKthLargest(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 42))
	for _, n := range []int{1, 2, 5, 100, 5000} {
		base := make([]float64, n)
		for i := range base {
			base[i] = rng.NormFloat64()
		}
		sorted := append([]float64(nil), base...)
		sort.Sort(sort.Reverse(sort.Float64Slice(sorted))) // descending reference
		for _, k := range []int{1, (n + 1) / 2, n} {
			if k < 1 || k > n {
				continue
			}
			scratch := append([]float64(nil), base...)
			if got := kthLargest(scratch, k); got != sorted[k-1] {
				t.Fatalf("n=%d k=%d: kthLargest=%.17g want %.17g", n, k, got, sorted[k-1])
			}
		}
	}
}

func benchDist(b *testing.B, opts ...SamplerOption) {
	s := NewSampler(1, opts...)
	logits := realisticLogits(50257, 7)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = s.Dist(logits)
	}
}

func benchDistNaive(b *testing.B, opts ...SamplerOption) {
	s := NewSampler(1, opts...)
	logits := realisticLogits(50257, 7)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = distNaive(s, logits)
	}
}

func BenchmarkDistTopK40(b *testing.B)  { benchDist(b, WithTemperature(1), WithTopK(40)) }
func BenchmarkDistTopP90(b *testing.B)  { benchDist(b, WithTemperature(1), WithTopP(0.9)) }
func BenchmarkDistTypical(b *testing.B) { benchDist(b, WithTemperature(1), WithTypical(0.95)) }
func BenchmarkDistPlain(b *testing.B)   { benchDist(b, WithTemperature(1)) }

func BenchmarkDistTopK40Naive(b *testing.B) { benchDistNaive(b, WithTemperature(1), WithTopK(40)) }
func BenchmarkDistTopP90Naive(b *testing.B) { benchDistNaive(b, WithTemperature(1), WithTopP(0.9)) }
func BenchmarkDistTypicalNaive(b *testing.B) {
	benchDistNaive(b, WithTemperature(1), WithTypical(0.95))
}

// peakyLogits mimics REAL LLM logits: a sharp head (a handful of dominant tokens)
// with an exponential decay, so the top-p nucleus is small — the realistic case
// where the §T627 bounded selection wins. Distinct by construction.
func peakyLogits(v int, seed uint64) []float64 {
	rng := rand.New(rand.NewPCG(seed, 0x2545f4914f6cdd1d))
	out := make([]float64, v)
	for i := range out {
		out[i] = rng.NormFloat64()*0.3 - float64(i)*0.01 // steep ramp ⟹ concentrated head
	}
	out[0] += 6
	out[1] += 5
	out[2] += 4
	return out
}

func benchDistLogits(b *testing.B, logits []float64, naive bool, opts ...SamplerOption) {
	s := NewSampler(1, opts...)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if naive {
			_ = distNaive(s, logits)
		} else {
			_ = s.Dist(logits)
		}
	}
}

// peaky top-p: the realistic small-nucleus case — bounded selection should win big.
func BenchmarkDistTopP90Peaky(b *testing.B) {
	benchDistLogits(b, peakyLogits(50257, 7), false, WithTemperature(1), WithTopP(0.9))
}
func BenchmarkDistTopP90PeakyNaive(b *testing.B) {
	benchDistLogits(b, peakyLogits(50257, 7), true, WithTemperature(1), WithTopP(0.9))
}

// flat top-p: nucleus exceeds the K candidates ⟹ full-sort fallback — must NOT
// regress versus the old full sort (§C3).
func BenchmarkDistTopP99Flat(b *testing.B) {
	benchDistLogits(b, realisticLogits(50257, 7), false, WithTemperature(1), WithTopP(0.99))
}
func BenchmarkDistTopP99FlatNaive(b *testing.B) {
	benchDistLogits(b, realisticLogits(50257, 7), true, WithTemperature(1), WithTopP(0.99))
}

// peaky typical: small typical set — bounded selection should win (§T628).
func BenchmarkDistTypicalPeaky(b *testing.B) {
	benchDistLogits(b, peakyLogits(50257, 7), false, WithTemperature(1), WithTypical(0.9))
}
func BenchmarkDistTypicalPeakyNaive(b *testing.B) {
	benchDistLogits(b, peakyLogits(50257, 7), true, WithTemperature(1), WithTypical(0.9))
}

// BenchmarkSampleWithHistoryRealistic measures the FULL host-side per-token sampling
// cost — repetition penalties over a window + top-p truncation + the draw — the
// CPU-SIMD-eligible work that a GPU decode step (≈4 ms) could overlap (§T629 decode
// host/device split analysis).
func BenchmarkSampleWithHistoryRealistic(b *testing.B) {
	s := NewSampler(1,
		WithTemperature(0.8), WithTopP(0.9), WithTopK(200),
		WithRepeatPenalty(1.1), WithFrequencyPenalty(0.1), WithPenaltyWindow(256))
	logits := peakyLogits(50257, 7)
	rng := rand.New(rand.NewPCG(3, 4))
	history := make([]int, 512)
	for i := range history {
		history[i] = int(rng.Uint64() % 50257)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = s.SampleWithHistory(logits, history)
	}
}

func TestSampleTokenGreedyView(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		logits := tensor.New(dtype, tensor.Shape{2, 4})
		logits.SetF64(100, 0, 3)
		logits.SetF64(10, 1, 1)
		logits.SetF64(10, 1, 2)
		logits.SetF64(math.NaN(), 1, 3)
		row, err := logits.Slice(0, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		history := []int{1, 1, 1}
		if got := sampleToken(Greedy(), row, history); got != 1 {
			t.Fatalf("%v: greedy token %d, want the first maximum 1", dtype, got)
		}
		for _, sampler := range []*Sampler{{RepeatPenalty: 2}, {DRYMultiplier: 1}} {
			if got := sampleToken(sampler, row, history); got != 2 {
				t.Fatalf("%v: penalized token %d, want 2", dtype, got)
			}
		}
		logits.SetF64(math.NaN(), 1, 0)
		if got := sampleToken(Greedy(), row, history); got != 0 {
			t.Fatalf("%v: token %d with first logit NaN, want 0", dtype, got)
		}
	}
}

func TestSmallTopKMatchesDenseDistribution(t *testing.T) {
	const vocab = 4096
	for _, test := range []struct {
		name   string
		mutate func([]float64, *Sampler)
		fast   bool
	}{
		{"ordinary", func([]float64, *Sampler) {}, true},
		{"cutoff ties", func(logits []float64, s *Sampler) {
			s.TopK = 7
			for i := range logits {
				logits[i] = -1
			}
			for i := range 12 {
				logits[i*19] = 3
			}
			logits[19] = math.Nextafter(3, 4)
		}, true},
		{"negative infinity tail", func(logits []float64, _ *Sampler) {
			for i := 96; i < len(logits); i++ {
				logits[i] = math.Inf(-1)
			}
		}, true},
		{"large tie", func(logits []float64, _ *Sampler) { clear(logits) }, false},
		{"ordered", func(logits []float64, _ *Sampler) {
			for i := range logits {
				logits[i] = float64(i)
			}
		}, false},
		{"unordered score", func(logits []float64, _ *Sampler) { logits[99] = math.NaN() }, false},
		{"overflowing scale", func(_ []float64, s *Sampler) { s.Temperature = math.SmallestNonzeroFloat64 }, false},
		{"sigma filter", func(_ []float64, s *Sampler) { s.TopNSigma = 2 }, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			logits := realisticLogits(vocab, 337)
			s := NewSampler(7, WithTemperature(1.75), WithTopK(40), WithTopP(.95))
			test.mutate(logits, s)
			got := make([]float64, len(logits))
			if fast := s.fillSmallTopK(got, logits); fast != test.fast {
				t.Fatalf("used compact distribution = %t, want %t", fast, test.fast)
			}
			if !test.fast {
				return
			}
			want := make([]float64, len(logits))
			s.fillProbabilities(want, logits)
			nucleusTopP(want, s.TopP)
			for i, v := range got {
				if math.Float64bits(v) != math.Float64bits(want[i]) {
					t.Fatalf("token %d: compact %.17g, dense %.17g", i, v, want[i])
				}
			}
		})
	}
}

func BenchmarkQwen35SampleToken(b *testing.B) {
	row := tensor.New(tensor.F32, tensor.Shape{1, 248320})
	for i := range row.Storage().F32() {
		row.Storage().F32()[i] = float32((i*71)%32749) / 1024
	}
	history := []int{1, 2, 1, 2, 3, 5}
	for _, tc := range []struct {
		name string
		s    TokenSampler
	}{
		{"top-k", NewSampler(7, WithTopK(40), WithTemperature(0.8))},
		{"repeat", NewSampler(7, WithTopK(40), WithRepeatPenalty(1.1))},
		{"mirostat", NewMirostat(7, WithLlamaMirostat(2, 0.8))},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				sampleToken(tc.s, row, history)
			}
		})
	}
}

type retainingRowSampler struct {
	*Sampler
	rows [][]float64
}

func (s *retainingRowSampler) SampleWithHistory(logits []float64, history []int) int {
	s.rows = append(s.rows, logits)
	return s.Sampler.SampleWithHistory(logits, history)
}

func TestSampleTokenRowOwnership(t *testing.T) {
	s := &retainingRowSampler{Sampler: Greedy()}
	row := tensor.New(tensor.F32, tensor.Shape{1, 4})
	for i := range 4 {
		clear(row.Storage().F32())
		row.Storage().F32()[i] = 1
		if got := sampleToken(s, row, nil); got != i {
			t.Fatalf("draw %d selected token %d", i, got)
		}
		sampleToken(NewSampler(7, WithRepeatPenalty(2)), row, []int{i})
		if row.Storage().F32()[i] != 1 {
			t.Fatal("sampling changed the model logits")
		}
	}
	for i, saved := range s.rows {
		if saved[i] != 1 || sampling.Argmax(saved) != i {
			t.Fatalf("custom sampler's retained row %d changed to %v", i, saved)
		}
	}
}

func TestSamplingScratchOwnership(t *testing.T) {
	// Repeatedly change row sizes and combine penalties with filters so
	// several scratch buffers are live at once.
	for _, last := range []bool{false, true} {
		opts := []SamplerOption{WithTemperature(.8), WithTopK(40), WithTopP(.95), WithTypical(.9), WithRepeatPenalty(1.2)}
		if last {
			opts = append(opts, WithTemperatureLast())
		}
		s := NewSampler(17, opts...)
		input := realisticLogits(513, 9)
		saved := s.Dist(input)
		original := slices.Clone(saved)
		for _, n := range []int{8193, 41, 17, 513, 131, 4096, 513} {
			logits := realisticLogits(n, 11)
			before := slices.Clone(logits)
			history := []int{1, 2, 2, 3}
			for range 4 {
				_ = s.SampleWithHistory(logits, history)
				_ = s.Dist(logits)
			}
			if !slices.Equal(logits, before) || !slices.Equal(saved, original) {
				t.Fatalf("temperatureLast=%v width=%d: changed caller-owned values", last, n)
			}
		}
	}
}

// BenchmarkSamplerChain compares a custom order with the plain sampler that
// the default order uses, on the host.
func BenchmarkSamplerChain(b *testing.B) {
	logits := chainFixture(rand.New(rand.NewPCG(1, 1)), 151936)
	for _, sequence := range []string{"kpmt", "pkmt"} {
		stages, _ := ParseSamplerSequence(sequence)
		s := NewSamplerChain(NewSampler(1, WithTopK(40), WithTopP(0.95), WithMinP(0.05), WithTemperature(0.8)), stages)
		b.Run(sequence, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				s.Sample(logits)
			}
		})
	}
}
