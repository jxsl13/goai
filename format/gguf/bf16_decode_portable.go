//go:build !arm64 && !amd64

package gguf

func bf16DecodeNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeFourNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeEightNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeMixedNative(_ []float32, _ []byte, _ []float32, _, _, _ int) bool { return false }

func bf16DecodePairNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeGatherBatch([]float32, []byte, []float32, int, int, int) bool { return false }

func bf16DecodeAVX2([]float32, []byte, []float32, int) bool { return false }
