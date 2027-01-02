package classic

import "testing"

type repeatedLloydCase struct {
	lloydCase
	distinct int
}

var repeatedLloydCases = []repeatedLloydCase{
	{lloydCase{"flags", 8192, 128, 16, 30, 0}, 128},
	{lloydCase{"wideBits", 8192, 512, 32, 30, 0}, 256},
	{lloydCase{"sparseBits", 4096, 256, 64, 30, 0}, 512},
	{lloydCase{"real", 8192, 256, 16, 100, -.6}, 128},
	{lloydCase{"many", 4096, 256, 101, 100, -.6}, 384},
	{lloydCase{"wide", 4096, 1024, 32, 100, -.6}, 256},
	{lloydCase{"partial", 4096, 384, 13, 3, -.6}, 128},
	{lloydCase{"skew", 4096, 256, 16, 30, -.6}, 512},
}

func (tc repeatedLloydCase) repeatedData() ([][]float64, [][]float64) {
	base := tc.lloydCase
	base.n = tc.distinct
	rows, _ := base.data()
	x := gmmRows(tc.n, tc.d)
	for i, r := range x {
		j := i % tc.distinct
		if i >= tc.distinct && tc.name == "skew" && i%4 != 0 {
			j = i % tc.k
		}
		copy(r, rows[j])
	}
	return x, x[:tc.k]
}

func BenchmarkLloydRepeated(b *testing.B) {
	for _, tc := range repeatedLloydCases {
		x, init := tc.repeatedData()
		a := olsCSR(x)
		b.Run(tc.name+"/dense", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := KMeans(x, init, tc.steps); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/csr", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := KMeansCSR(a, init, tc.steps); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func exportRepeatedLloyd(t *testing.T, csr bool) {
	for _, tc := range repeatedLloydCases {
		exportLloydInput(t, []lloydCase{tc.lloydCase}, func(_ lloydCase) ([][]float64, [][]float64) { return tc.repeatedData() }, func(x, init [][]float64, steps int) ([][]float64, []int, error) {
			if csr {
				return KMeansCSR(olsCSR(x), init, steps)
			}
			return KMeans(x, init, steps)
		})
	}
}

func TestExportLloydRepeated(t *testing.T)      { exportRepeatedLloyd(t, true) }
func TestExportLloydRepeatedDense(t *testing.T) { exportRepeatedLloyd(t, false) }
