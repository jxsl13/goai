//go:build !arm64 || purego || race

package audio

func pcmBlocks(_ []float32, _ []byte, _ uint16, _, _ int) int { return 0 }

func pcmSixBlocks(_ []float32, _ []byte) int { return 0 }
