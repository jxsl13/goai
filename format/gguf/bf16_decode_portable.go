//go:build !arm64 && !amd64

package gguf

func bf16DecodeNative(_ []float32, _ []byte, _ []float32) bool { return false }

func bf16DecodeFourNative(_ []float32, _ []byte, _ []float32) bool { return false }
