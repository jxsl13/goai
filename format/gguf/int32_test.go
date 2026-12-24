package gguf

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestI32RoundTrip(t *testing.T) {
	want := []float32{0, 1, -1, 255, 1 << 24, -1 << 24}
	data, err := Quantize(tensor.FromFloat32(tensor.Shape{2, 3}, want), I32)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) != 4*len(want) || data[12] != 255 || data[8] != 255 || data[11] != 255 {
		t.Fatalf("encoded as % x", data)
	}
	got, err := Dequantize(data, I32, len(want))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Storage().F32(), want) {
		t.Errorf("decoded %v, want %v", got.Storage().F32(), want)
	}
}

func TestI32RejectsInexactValues(t *testing.T) {
	for _, v := range []float32{0.5, 1<<24 + 2, float32(math.NaN()), float32(math.Inf(-1))} {
		if _, err := Quantize(tensor.FromFloat32(tensor.Shape{1}, []float32{v}), I32); err == nil {
			t.Errorf("encoding %v: no error", v)
		}
	}
	if _, err := Dequantize([]byte{1, 0, 0, 1}, I32, 1); err == nil {
		t.Error("decoding 2^24+1: no error")
	}
	if _, err := Dequantize([]byte{1, 0, 0}, I32, 1); err == nil {
		t.Error("truncated data: no error")
	}
}
