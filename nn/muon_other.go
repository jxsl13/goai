//go:build !darwin || !arm64

package nn

func muonGramView(int, int) bool                                                     { return false }
func muonGram16([]float64, []float64, int, int) bool                                 { return false }
func muonApply16([]float64, []float64, []float64, []float64, int, int, float64) bool { return false }

func muonTranspose([]float64, []float64, int, int) bool { return false }

func muonWideStep(x, gram, bm, bx []float64, r, n int, a, b, c float64) bool { return false }
