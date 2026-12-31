//go:build !arm64 || purego || race

package classic

const nbVectorFit = false

func nbMeans(_ [][]float64, _ []int, _ [][]float64, _ []float64, lo, _ int) int           { return lo }
func nbVariances(_ [][]float64, _ []int, _, _ [][]float64, _, _ []float64, lo, _ int) int { return lo }

func nbScore4(x [][]float64, theta, norm, inv []float64, prior float64) [4]float64 {
	return nbScalar4(x, theta, norm, inv, prior)
}

func (m *GaussianNB) scoreTiles(_ [][]float64, _ []float64, _ []int, first, _ int) int { return first }
