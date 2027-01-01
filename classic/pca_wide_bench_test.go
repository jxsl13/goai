package classic

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

var widePCACases = []struct {
	name    string
	n, d, k int
	weak    bool
}{
	{"tiny", 9, 53, 4, false},
	{"short", 16, 512, 6, false},
	{"wide", 32, 1024, 10, false},
	{"pixels", 64, 4096, 16, false},
	{"odd", 47, 777, 13, false},
	{"squareGram", 128, 384, 32, false},
	{"weak", 32, 1024, 12, true},
	{"all", 64, 512, 64, false},
	{"null", 33, 513, 50, true},
	{"opposite", 129, 256, 16, false},
	{"sensors", 1024, 192, 12, false},
	{"padded", 512, 256, 24, false},
	{"fullBasis", 96, 128, 128, false},
	{"distinct", 512, 128, 20, false},
	{"late", 256, 128, 10, false},
}

func widePCAData(n, d int, weak bool) [][]float64 {
	x, _ := spatialData(n, d)
	if weak {
		for _, row := range x {
			for j := 5; j < d; j++ {
				row[j] = row[j%5]
			}
		}
	}
	return x
}

func pcaFeatureData(name string, n, d int, weak bool) [][]float64 {
	x := widePCAData(n, d, weak)
	for _, row := range x {
		switch name {
		case "opposite", "fullBasis":
			for j := 23; j < d; j++ {
				row[j] = row[j%23]
				if j%2 == 0 {
					row[j] = -row[j]
				}
			}
		case "sensors":
			for j := 32; j < d; j++ {
				row[j] = row[j%32]
			}
		case "padded":
			for j := range row {
				if j%8 != 0 {
					row[j] = float64(j % 3)
				}
			}
		case "late":
			for j := 16; j < d; j++ {
				row[j] = row[j%16]
			}
		}
	}
	if name == "late" {
		x[n-2][d-1] += 1
		x[n-3][d-1] -= 1
	}
	return x
}

func BenchmarkPCAWide(b *testing.B) {
	for _, tc := range widePCACases {
		x := pcaFeatureData(tc.name, tc.n, tc.d, tc.weak)
		b.Run(fmt.Sprintf("%s/n%d_d%d_k%d", tc.name, tc.n, tc.d, tc.k), func(b *testing.B) {
			for b.Loop() {
				var p PCA
				if err := p.Fit(x, tc.k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportPCAWide(t *testing.T) {
	dir := os.Getenv("GOAI_PCA_WIDE_DIR")
	if dir == "" {
		t.Skip("set GOAI_PCA_WIDE_DIR to export")
	}
	for _, tc := range widePCACases {
		x := pcaFeatureData(tc.name, tc.n, tc.d, tc.weak)
		var p PCA
		if err := p.Fit(x, tc.k); err != nil {
			t.Fatal(err)
		}
		prefix := filepath.Join(dir, tc.name)
		perfWriteCSV(t, prefix+".x", x, nil)
		perfWriteCSV(t, prefix+".mean", [][]float64{p.Mean}, nil)
		perfWriteCSV(t, prefix+".var", [][]float64{p.ExplainedVariance}, nil)
		perfWriteCSV(t, prefix+".v", p.Components, nil)
	}
}
