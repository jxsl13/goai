//go:build !arm64 || purego

package realfft

type stageData struct{}

func (*fftStage) pairRoots() bool                     { return false }
func (*fftStage) prepare()                            {}
func (s *fftStage) two(dst, src []complex128, _ bool) { s.scalarTwo(dst, src) }
func (s *fftStage) three(dst, src []complex128)       { s.scalarThree(dst, src) }
func (s *fftStage) five(dst, src []complex128)        { s.scalarFive(dst, src) }

func splitPairs(_ []complex128, _ int, _, _ []complex128, _ float64) int { return 1 }

func (s *fftStage) seven(dst, src []complex128) { s.scalarSeven(dst, src) }

func conjugatePrefix(src, kernel []complex128) int { return 0 }

func startThreeColumns[T float32 | float64](_ *[4][]complex128, _ []complex128, _ []T, _, _, _ int, _ bool) bool {
	return false
}
