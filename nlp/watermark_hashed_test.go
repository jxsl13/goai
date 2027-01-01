package nlp_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func hashedWatermark(t testing.TB, vocab int, opts ...nlp.WatermarkOption) *nlp.Watermark {
	t.Helper()
	w, err := nlp.NewWatermark(vocab, append(opts, nlp.WithWatermarkHashedLists(true))...)
	if err != nil {
		t.Fatal(err)
	}
	return w
}

func randomTokens(rng *rand.Rand, n, vocab int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = rng.IntN(vocab)
	}
	return out
}

// Marked text outlives the process that wrote it, so the lists must never change.
func TestWatermarkHashedListsAreStable(t *testing.T) {
	w := hashedWatermark(t, 40, nlp.WithWatermarkKey(2024))
	var got []int
	for id, green := range w.GreenMask(7) {
		if green {
			got = append(got, id)
		}
	}
	// Derived independently in Python from the SplitMix64 definition.
	if want := []int{5, 9, 15, 18, 20, 24, 28, 32, 33}; !slices.Equal(got, want) {
		t.Fatalf("green list after token 7 = %v, want %v", got, want)
	}
}

// GreenMask, BiasLogits and Detect each test tokens on their own path.
func TestWatermarkHashedPathsAgree(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for range 200 {
		vocab := 1 + rng.IntN(600)
		w := hashedWatermark(t, vocab, nlp.WithWatermarkGamma(0.05+0.9*rng.Float64()),
			nlp.WithWatermarkDelta(3*rng.NormFloat64()), nlp.WithWatermarkKey(rng.Uint64()))
		logits := make([]float64, vocab)
		for i := range logits {
			logits[i] = rng.NormFloat64()
		}
		logits[rng.IntN(vocab)] = math.Copysign(0, -1)
		logits[rng.IntN(vocab)] = math.Inf(-1)
		prev := rng.IntN(vocab)
		biased, err := w.BiasLogits(logits, prev)
		if err != nil {
			t.Fatal(err)
		}
		for i, green := range w.GreenMask(prev) {
			want := logits[i]
			if green {
				want += w.Delta
			}
			if math.Float64bits(biased[i]) != math.Float64bits(want) {
				t.Fatalf("vocab %d logit %d = %v, want %v", vocab, i, biased[i], want)
			}
		}
		tokens := randomTokens(rng, 1+rng.IntN(60), vocab)
		want := 0
		for i, tok := range tokens[1:] {
			if w.GreenMask(tokens[i])[tok] {
				want++
			}
		}
		if _, green, scored := w.Detect(tokens); green != want || scored != len(tokens)-1 {
			t.Fatalf("Detect = %d of %d, want %d of %d", green, scored, want, len(tokens)-1)
		}
	}
}

// Unmarked text must give a standard normal z, or the threshold loses its meaning.
// Sequential ids and keys are the hardest inputs for a weak hash.
func TestWatermarkHashedNullDistribution(t *testing.T) {
	const texts, length = 4000, 257
	rng := rand.New(rand.NewPCG(5, 6))
	for _, gamma := range []float64{0.1, 0.25, 0.5} {
		for name, text := range map[string]func(k int) []int{
			"random": func(int) []int { return randomTokens(rng, length, 32000) },
			"sequential": func(k int) []int {
				out := make([]int, length)
				for i := range out {
					out[i] = (k + i) % 32000
				}
				return out
			},
		} {
			var sum, squares float64
			above := 0
			for k := range texts {
				w := hashedWatermark(t, 32000, nlp.WithWatermarkGamma(gamma), nlp.WithWatermarkKey(uint64(k)))
				z, _, _ := w.Detect(text(k))
				sum += z
				squares += z * z
				if z > nlp.WatermarkZThreshold {
					above++
				}
			}
			mean, variance := sum/texts, squares/texts
			// Five standard errors of a unit normal sample.
			if math.Abs(mean) > 5/math.Sqrt(texts) || math.Abs(variance-1) > 5*math.Sqrt(2.0/texts) || above > 4 {
				t.Errorf("gamma %v %s: mean %.3f variance %.3f, %d of %d above the threshold",
					gamma, name, mean, variance, above, texts)
			}
		}
	}
}

// A list holds gamma of the vocabulary, and two lists overlap by gamma squared.
func TestWatermarkHashedListsAreIndependent(t *testing.T) {
	const vocab = 128256
	check := func(name string, got int, p float64) {
		t.Helper()
		if sd := math.Sqrt(vocab * p * (1 - p)); math.Abs(float64(got)-vocab*p) > 5*sd {
			t.Errorf("%s: %d tokens, want %.0f ± %.0f", name, got, vocab*p, 5*sd)
		}
	}
	w, other := hashedWatermark(t, vocab), hashedWatermark(t, vocab, nlp.WithWatermarkKey(1))
	for prev := range 20 {
		a, next, keyed := w.GreenMask(prev), w.GreenMask(prev+1), other.GreenMask(prev)
		size, both, shared, shifted := 0, 0, 0, 0
		for i, green := range a {
			if !green {
				continue
			}
			size++
			if next[i] {
				both++
			}
			if keyed[i] {
				shared++
			}
			if i > 0 && next[i-1] {
				shifted++
			}
		}
		check("list size", size, 0.25)
		check("next token's list", both, 0.0625)
		check("other key's list", shared, 0.0625)
		check("next token's list, shifted", shifted, 0.0625)
	}
}

// Text sampled under the bias is found with the right key and setting only.
func TestWatermarkHashedRoundTrip(t *testing.T) {
	const vocab = 2000
	rng := rand.New(rand.NewPCG(7, 8))
	w := hashedWatermark(t, vocab, nlp.WithWatermarkKey(42))
	sampler := w.Sampler(nlp.NewSampler(9))
	tokens := []int{1}
	logits := make([]float64, vocab)
	for len(tokens) < 300 {
		for i := range logits {
			logits[i] = rng.NormFloat64()
		}
		tokens = append(tokens, sampler.SampleWithHistory(logits, tokens))
	}
	if z, _, _ := w.Detect(tokens); z < 8 {
		t.Errorf("z = %.2f with the right key", z)
	}
	shuffled, _ := nlp.NewWatermark(vocab, nlp.WithWatermarkKey(42))
	for name, d := range map[string]*nlp.Watermark{
		"wrong key": hashedWatermark(t, vocab, nlp.WithWatermarkKey(43)), "shuffled lists": shuffled,
	} {
		if d.IsWatermarked(tokens) {
			t.Errorf("%s: unmarked text was flagged", name)
		}
	}
}

// Ids outside the vocabulary are scored as red, as with the shuffled lists.
func TestWatermarkDetectForeignTokens(t *testing.T) {
	for _, hashed := range []bool{false, true} {
		w, _ := nlp.NewWatermark(8, nlp.WithWatermarkGamma(0.99), nlp.WithWatermarkHashedLists(hashed))
		if _, green, scored := w.Detect([]int{1, -1, 8, 1 << 40}); green != 0 || scored != 3 {
			t.Errorf("hashed %v: %d of %d green, want 0 of 3", hashed, green, scored)
		}
	}
}

func ExampleWithWatermarkHashedLists() {
	w, _ := nlp.NewWatermark(32000, nlp.WithWatermarkKey(2024), nlp.WithWatermarkHashedLists(true))
	logits := make([]float64, 32000)
	tokens := []int{0}
	for len(tokens) < 40 {
		biased, _ := w.BiasLogits(logits, tokens[len(tokens)-1])
		tokens = append(tokens, nlp.Greedy().Sample(biased))
	}
	fmt.Println(w.IsWatermarked(tokens))
	// Output:
	// true
}

// BenchmarkWatermarkLists covers the cells of internal/benchcompare/watermark_compare.py.
func BenchmarkWatermarkLists(b *testing.B) {
	for _, vocab := range []int{32000, 128256} {
		rng := rand.New(rand.NewPCG(1, 2))
		tokens := randomTokens(rng, 2049, vocab)
		logits := make([]float64, vocab)
		for i := range logits {
			logits[i] = rng.NormFloat64()
		}
		for _, hashed := range []bool{false, true} {
			w, err := nlp.NewWatermark(vocab, nlp.WithWatermarkHashedLists(hashed))
			if err != nil {
				b.Fatal(err)
			}
			name := fmt.Sprintf("vocab%d/hashed=%v", vocab, hashed)
			for _, n := range []int{128, 512, 2048} {
				b.Run(fmt.Sprintf("%s/detect%d", name, n), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						w.Detect(tokens[:n+1])
					}
				})
			}
			b.Run(name+"/bias", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := w.BiasLogits(logits, 7); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
