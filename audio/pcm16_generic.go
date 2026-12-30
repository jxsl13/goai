//go:build !arm64 || purego

package audio

func pcm16Blocks(out []float32, src []byte, channels int) int { return 0 }
