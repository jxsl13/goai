//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// temperatureLastReference filters values at temperature 1 (top-k, top-p,
// min-p) and draws from the survivors at temperature t in token order.
func temperatureLastReference(values []float32, d gpudecode.MaskedSampleDraw) int {
	peak := slices.Max(values)
	order := make([]int, len(values))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case values[a] > values[b]:
			return -1
		case values[a] < values[b]:
			return 1
		}
		return 0
	})
	if d.TopK > 0 && d.TopK < len(order) {
		order = order[:d.TopK]
	}
	var total float64
	for _, i := range order {
		total += math.Exp(float64(values[i] - peak))
	}
	keep := make([]bool, len(values))
	var cumulative float64
	for _, i := range order {
		p := math.Exp(float64(values[i]-peak)) / total
		if d.MinP > 0 && p < float64(d.MinP)/total { // the peak has p = 1/total
			break
		}
		keep[i] = true
		cumulative += p
		if d.TopP > 0 && d.TopP < 1 && cumulative >= float64(d.TopP) {
			break
		}
	}
	var heated float64
	weights := make([]float64, len(values))
	for i, k := range keep {
		if k {
			weights[i] = math.Exp(float64(values[i]-peak) / d.Temperature)
			heated += weights[i]
		}
	}
	target := d.Uniform * heated
	for i, w := range weights {
		if target -= w; w > 0 && target <= 0 {
			return i
		}
	}
	return -1
}

// TestMaskedSamplingTemperatureLastKeepsTinyCandidates checks that a token
// whose temperature-1 weight rounds to zero is still drawn at its heated
// probability, while filters at temperature 1 still remove it.
func TestMaskedSamplingTemperatureLastKeepsTinyCandidates(t *testing.T) {
	const width = 4096
	masks := make([]uint32, (width+31)/32)
	for i := range masks {
		masks[i] = math.MaxUint32
	}
	for _, tc := range []struct {
		name  string
		head  []float32
		draw  gpudecode.MaskedSampleDraw
		drawn []int // tokens the grid must reach
	}{
		{"heated, no filters", []float32{0, -30}, gpudecode.MaskedSampleDraw{Temperature: 10, TopP: 1}, []int{0, 1}},
		{"top-k past representable tokens", []float32{0, -29, -31, -35}, gpudecode.MaskedSampleDraw{Temperature: 8, TopK: 3}, []int{0, 1, 2}},
		{"min-p removes tiny tokens", []float32{0, -1, -29}, gpudecode.MaskedSampleDraw{Temperature: 10, MinP: 0.05}, []int{0, 1}},
		{"top-p removes tiny tokens", []float32{0, -0.5, -29}, gpudecode.MaskedSampleDraw{Temperature: 10, TopP: 0.9}, []int{0, 1}},
		{"cooled", []float32{0, -0.5, -2}, gpudecode.MaskedSampleDraw{Temperature: 0.5, TopP: 1}, []int{0, 1, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values := make([]float32, width)
			for i := range values {
				values[i] = -1000
			}
			// Token 0 stays negligible at every temperature, so a draw at
			// u = 0 must skip it.
			copy(values[1:], tc.head)
			buf, err := NewDeviceBufferF32(values)
			if err != nil {
				t.Fatal(err)
			}
			defer buf.Release()
			seen := map[int]bool{}
			uncertified := 0
			for step := range 200 {
				d := tc.draw
				d.TemperatureLast, d.Uniform = true, float64(step)/200
				want := temperatureLastReference(values, d)
				out := make([]gpudecode.MaskedSampleResult, 1)
				if err := buf.SampleMaskedRowsInto(width, masks, []gpudecode.MaskedSampleDraw{d}, out); err != nil {
					t.Fatal(err)
				}
				switch got := int(out[0].Token); {
				case got < 0:
					uncertified++
				case got != want:
					t.Fatalf("u=%g sampled %d, want %d", d.Uniform, got, want)
				default:
					seen[got] = true
				}
			}
			for _, id := range tc.drawn {
				if id++; !seen[id] {
					t.Errorf("token %d never drawn; drew %v", id, seen)
				}
			}
			// Only u = 0 lacks a margin to certify; it goes to the host.
			if len(seen) != len(tc.drawn) || uncertified > 1 {
				t.Errorf("drew %v with %d uncertified draws, want exactly %v shifted by one", seen, uncertified, tc.drawn)
			}
		})
	}
}
