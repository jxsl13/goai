//go:build !arm64 || purego

package realfft

func (s *fftStage) four(dst, src []complex128) { s.scalarFour(dst, src) }
