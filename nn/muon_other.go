//go:build !darwin || !arm64

package nn

func muonGramView(int, int) bool                                                     { return false }
func muonGram16([]float64, []float64, int, int) bool                                 { return false }
func muonApply16([]float64, []float64, []float64, []float64, int, int, float64) bool { return false }

func muonTranspose16([]float64, []float64, int, int) bool { return false }
