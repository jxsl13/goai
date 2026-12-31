//go:build !arm64 || purego

package realfft

type stageData struct{}

func (*fftStage) prepare()                      {}
func (s *fftStage) two(dst, src []complex128)   { s.scalarTwo(dst, src) }
func (s *fftStage) three(dst, src []complex128) { s.scalarThree(dst, src) }
func (s *fftStage) five(dst, src []complex128)  { s.scalarFive(dst, src) }

func splitPairs(_ []complex128, _ int, _, _ []complex128, _ float64) int { return 1 }
