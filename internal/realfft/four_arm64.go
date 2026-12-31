//go:build !purego

package realfft

//go:noescape
func fourPairs(dst, src, roots *complex128, quarter, width int)

//go:noescape
func firstFour(dst, src *complex128, quarter int)

func (s *fftStage) four(dst, src []complex128) {
	if s.width == 1 {
		firstFour(&dst[0], &src[0], len(src)/4)
		return
	}
	if s.width%2 == 0 {
		fourPairs(&dst[0], &src[0], &s.roots[0], len(src)/4, s.width)
		return
	}
	s.scalarFour(dst, src)
}
