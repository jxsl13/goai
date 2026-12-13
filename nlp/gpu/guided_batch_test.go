package gpu

import (
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type ambiguousNucleus struct {
	logits []float32
	rows   int
}

func (d *ambiguousNucleus) sampleMaskedRows(_ []uint32, _ []gpudecode.MaskedSampleDraw, out []gpudecode.MaskedSampleResult) error {
	for i := range out {
		out[i].Token = -1
	}
	return nil
}

func (d *ambiguousNucleus) downloadLogitsRow(_ int, dst []float32) error {
	d.rows++
	copy(dst, d.logits)
	return nil
}

func TestNucleusFallbackKeepsSeededVariate(t *testing.T) {
	const seed = 538
	values := []float32{2, 1, 0, -1, 1.8}
	probe := &ambiguousNucleus{logits: values}
	options := []nlp.SamplerOption{nlp.WithTemperature(0.8), nlp.WithTopP(0.9)}
	step := batchIteration{
		maskedIDs:      make([]int32, 1),
		masks:          make([][]uint32, 1),
		scoreCounts:    []int32{-1},
		sampleDraws:    []gpudecode.MaskedSampleDraw{{Row: 0, Temperature: 0.8, TopP: 0.9}},
		sampleSamplers: []*nlp.Sampler{nlp.NewSampler(seed, options...)},
	}
	ref := nlp.NewSampler(seed, options...)
	logits := make([]float64, len(values))
	for i, value := range values {
		logits[i] = float64(value)
	}
	for i := range 32 {
		if err := step.drawMaskedRows(probe, len(values)); err != nil {
			t.Fatal(err)
		}
		if token, want := int(step.maskedIDs[0]), ref.Sample(logits); token != want {
			t.Fatalf("draw %d chose %d, want seeded reference %d", i, token, want)
		}
	}
	if probe.rows != 32 {
		t.Fatalf("downloaded %d ambiguous rows, want 32", probe.rows)
	}
}
