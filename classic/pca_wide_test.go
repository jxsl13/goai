package classic

import (
	"math"

	"slices"
	"sync"
	"testing"
)

func TestPCAWidePanels(t *testing.T) {
	for _, s := range [][3]int{{3, 7, 2}, {15, 89, 13}, {16, 97, 16}, {17, 99, 19}, {31, 319, 30}, {47, 777, 13}, {64, 512, 64}, {95, 201, 17}, {96, 193, 23}, {97, 195, 99}} {
		for _, weak := range []bool{false, true} {
			x := widePCAData(s[0], s[1], weak)
			checkPCABasis(t, x, s[2])
		}
	}
}

func TestPCAWidePoolOwnership(t *testing.T) {
	x := widePCAData(32, 1024, false)
	var p PCA
	if err := p.Fit(x, 10); err != nil {
		t.Fatal(err)
	}
	saved := make([][]float64, len(p.Components))
	for i, v := range p.Components {
		saved[i] = slices.Clone(v)
	}
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			var other PCA
			if err := other.Fit(widePCAData(31+i, 257, i%2 == 0), 17); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	for i, v := range p.Components {
		if !slices.Equal(v, saved[i]) || math.IsNaN(v[0]) {
			t.Fatal("reused a returned component")
		}
	}
}
