//go:build !arm64

package gguf

func bf16DecodePairNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeFourNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeEightNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeMixedNative(_ []float32, _ []byte, _ []float32, _, _, _ int) bool { return false }
