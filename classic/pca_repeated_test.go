package classic

import (
	"math"
	"slices"
	"testing"
)

func TestPCARepeatedBasis(t *testing.T) {
	for _, tc := range widePCACases {
		switch tc.name {
		case "weak", "opposite", "padded", "sensors", "null", "fullBasis":
		default:
			continue
		}
		t.Run(tc.name, func(t *testing.T) {
			x := pcaFeatureData(tc.name, tc.n, tc.d, tc.weak)
			checkPCABasis(t, x, tc.k)
			var model PCA
			if err := model.Fit(x, tc.k); err != nil {
				t.Fatal(err)
			}
			ref := PCA{Mean: slices.Clone(model.Mean)}
			if !ref.fitRepeated(x, tc.k) {
				t.Fatal("missed repeated features")
			}
			for i, v := range ref.Components {
				if !slices.Equal(v, model.Components[i]) {
					t.Fatalf("component %d changed on refit", i)
				}
			}
		})
	}
}

func TestPCARepeatedSingleGroup(t *testing.T) {
	for _, n := range []int{16, 17, 18, 19} {
		x := make([][]float64, n)
		for i := range x {
			x[i] = make([]float64, 37)
			for j := range x[i] {
				x[i][j] = float64(j)
			}
		}
		checkPCABasis(t, x, 37)
		for i, row := range x {
			for j := range row {
				row[j] = float64(i)
				if j%3 == 0 {
					row[j] = -row[j]
				}
			}
		}
		checkPCABasis(t, x, 37)
		var p PCA
		if err := p.Fit(x, 37); err != nil {
			t.Fatal(err)
		}
		want := float64(37*n*(n+1)) / 12
		if math.Abs(p.ExplainedVariance[0]-want) > 1e-12*want {
			t.Fatalf("variance %v want %v", p.ExplainedVariance[0], want)
		}
		for _, v := range p.ExplainedVariance[1:] {
			if v != 0 {
				t.Fatal("nonzero contrast variance")
			}
		}
	}
}

func TestPCARepeatedCollision(t *testing.T) {
	x := make([][]float64, 65)
	for i := range x {
		x[i] = make([]float64, 64)
		for j := range x[i] {
			x[i][j] = float64(i - 32)
		}
	}
	// Keep the mean and all three sampled entries unchanged.
	x[62][63]++
	x[63][63]--
	p := PCA{Mean: make([]float64, 64), ExplainedVariance: []float64{42}}
	if !p.fitRepeated(x, 2) || !(p.ExplainedVariance[1] > 0) {
		t.Fatal("failed to distinguish late mismatch")
	}
	checkPCABasis(t, x, 2)
	if err := p.Fit(x, 2); err != nil || !(p.ExplainedVariance[1] > 0) {
		t.Fatalf("lost second direction: %v %v", p.ExplainedVariance, err)
	}

	// Two independent disagreements cannot both be resolved by one retry.
	x[57][62]++
	x[58][62]--
	p.ExplainedVariance = []float64{42}
	if p.fitRepeated(x, 3) || !slices.Equal(p.ExplainedVariance, []float64{42}) {
		t.Fatal("accepted unequal columns or changed model on rejection")
	}
	checkPCABasis(t, x, 3)
}
