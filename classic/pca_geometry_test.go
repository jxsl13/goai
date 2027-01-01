package classic

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

var pcaGeometry = [][3]int{{4000, 40, 10}, {512, 128, 20}, {128, 256, 32}, {64, 512, 16}, {32, 1024, 10}}

func BenchmarkPCAGeometry(b *testing.B) {
	for _, s := range pcaGeometry {
		n, d, k := s[0], s[1], s[2]
		b.Run(fmt.Sprintf("n%d_d%d_k%d", n, d, k), func(b *testing.B) {
			x, _ := spatialData(n, d)
			b.ReportAllocs()
			for b.Loop() {
				var m PCA
				if err := m.Fit(x, k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Validate eigenpairs directly against the feature-space covariance
// operator without building d-by-d matrices. Includes the null space,
// where the choice of basis is non-unique.
func checkPCABasis(t *testing.T, x [][]float64, k int) {
	t.Helper()
	var p PCA
	if err := p.Fit(x, k); err != nil {
		t.Fatal(err)
	}
	checkFittedPCABasis(t, x, k, &p)
}

func checkFittedPCABasis(t *testing.T, x [][]float64, k int, p *PCA) {
	t.Helper()
	n, d := len(x), len(x[0])
	if len(p.Components) != k || len(p.ExplainedVariance) != k || len(p.Mean) != d {
		t.Fatal("unexpected shape")
	}
	var trace float64
	for _, row := range x {
		for j, v := range row {
			delta := v - p.Mean[j]
			trace += delta * delta
		}
	}
	trace /= float64(n - 1)
	maxError := 1e-9 * max(1., trace)
	var explained float64
	for c, v := range p.Components {
		if len(v) != d || len(v) != cap(v) {
			t.Fatalf("component shape %d", c)
		}
		lambda := p.ExplainedVariance[c]
		if !(lambda >= 0) || c > 0 && lambda > p.ExplainedVariance[c-1] {
			t.Fatalf("variance %d = %g", c, lambda)
		}
		explained += lambda
		for other, u := range p.Components[:c+1] {
			var dot float64
			for j := range v {
				dot += v[j] * u[j]
			}
			if other == c {
				dot--
			}
			if !(math.Abs(dot) < 1e-9) {
				t.Fatalf("basis (%d,%d) error %g", c, other, dot)
			}
		}
		cv := make([]float64, d)
		for _, row := range x {
			var score float64
			for j, a := range v {
				score += (row[j] - p.Mean[j]) * a
			}
			for j, value := range row {
				cv[j] += (value - p.Mean[j]) * score
			}
		}
		var err2 float64
		for j, a := range v {
			r := cv[j]/float64(n-1) - lambda*a
			err2 += r * r
		}
		if !(math.Sqrt(err2) < maxError) {
			t.Fatalf("eigenpair %d residual %g", c, math.Sqrt(err2))
		}
	}
	if k >= min(n-1, d) && math.Abs(trace-explained) > maxError {
		t.Fatalf("variance sum %g want %g", explained, trace)
	}
}

func TestPCAWide(t *testing.T) {
	for _, s := range [][3]int{{2, 4, 1}, {5, 10, 4}, {7, 15, 7}, {7, 15, 15}, {16, 131, 12}, {32, 1024, 10}, {12, 31, 31}} {
		x, _ := spatialData(s[0], s[1])
		checkPCABasis(t, x, s[2])
	}
	x, _ := spatialData(8, 41)
	for i := range x {
		for j := 3; j < len(x[i]); j++ {
			x[i][j] = x[i][j%3]
		}
	}
	checkPCABasis(t, x, 6)
	checkPCABasis(t, x, 41)
	for i := range x {
		clear(x[i])
	}
	checkPCABasis(t, x, 41)
	// Separated and very small positive eigenvalues, then exact zero.
	for i, s := range []float64{1, 1e-2, 1e-5} {
		x[2*i][i], x[2*i+1][i] = s, -s
	}
	checkPCABasis(t, x, 3)
	var p PCA
	if err := p.Fit(x, 3); err != nil {
		t.Fatal(err)
	}
	for i, s := range []float64{1, 1e-2, 1e-5} {
		want := 2 * s * s / 7
		if math.Abs(p.ExplainedVariance[i]/want-1) > 1e-9 || math.Abs(p.Components[i][i]) < 1-1e-9 {
			t.Fatalf("lost component %d: %g", i, p.ExplainedVariance[i])
		}
	}
}

func TestPCACompare(t *testing.T) {
	dir := os.Getenv("PCA_COMPARE_DIR")
	if dir == "" {
		t.Skip("run via internal/benchcompare/pca_compare.py")
	}
	for _, s := range pcaGeometry {
		n, d, k := s[0], s[1], s[2]
		x, _ := spatialData(n, d)
		name := fmt.Sprintf("%dx%d-k%d", n, d, k)
		prefix := filepath.Join(dir, name)
		perfWriteCSV(t, prefix+".x", x, nil)
		var times []int64
		var p PCA
		for rep := range 10 {
			p = PCA{}
			start := time.Now()
			err := p.Fit(x, k)
			elapsed := time.Since(start)
			if err != nil {
				t.Fatal(err)
			}
			if rep > 0 {
				times = append(times, elapsed.Nanoseconds())
			}
		}
		slices.Sort(times)
		fmt.Printf("PCA_MEDIAN %s %d %d\n", name, k, times[len(times)/2])
		perfWriteCSV(t, prefix+".mean", [][]float64{p.Mean}, nil)
		perfWriteCSV(t, prefix+".var", [][]float64{p.ExplainedVariance}, nil)
		perfWriteCSV(t, prefix+".v", p.Components, nil)
	}
}

func TestPCATall(t *testing.T) {
	for _, n := range []int{1024, 1025, 1026, 1027} {
		for _, d := range []int{16, 41, 96} {
			x, _ := spatialData(n, d)
			checkPCABasis(t, x, 8)
		}
	}
}

func TestPCASampleOrder(t *testing.T) {
	for d := 8; d <= pcaTallLimit; d++ {
		stride := (d + 3) &^ 3
		got := make([]float64, stride*d)
		want := make([]float64, stride*d)
		var block [4][pcaTallLimit]float64
		for rep := range 5 {
			for i := range block {
				for j := range d {
					block[i][j] = math.Sin(float64(j + 31*i + rep))
				}
			}
			for i := range d {
				for j := 0; j <= i; j++ {
					for r := range block {
						want[i*stride+j] += block[r][i] * block[r][j]
					}
				}
			}
			pcaAccumulate(got, stride, &block, 0, d/2)
			pcaAccumulate(got, stride, &block, d/2, d)
		}
		for i := range d {
			for j := 0; j <= i; j++ {
				if got[i*stride+j] != want[i*stride+j] {
					t.Fatalf("d%d (%d,%d) got %g want %g", d, i, j, got[i*stride+j], want[i*stride+j])
				}
			}
		}
	}
}
