//go:build arm64 || amd64

package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestBF16NativeMixedDecodeMatchesPortableBits(t *testing.T) {
	const n, k = 1025, 132
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*23)%97-48) / 64
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	rowsToTest := []int{2, 3, 5, 6, 7, 8}
	if runtime.GOARCH == "arm64" {
		rowsToTest = append(rowsToTest, 9, 12, 16, 24, 31, 32, 40, 48, 56, 64, 96, 127, 128, 192, 255, 256, 257, 384, 512, 513)
	}
	for _, rows := range rowsToTest {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			x := tensor.New(tensor.F32, tensor.Shape{rows, k})
			input := x.Storage().F32()
			for i := range input {
				input[i] = float32((i*19)%137-68) / 57
			}
			got := make([]float32, rows*n)
			if !bf16DecodeMixedNative(input, raw, got, rows, n, k) {
				t.Fatal("mixed decode did not use the native kernel")
			}
			for row := range rows {
				for col := range n {
					weights := raw[2*col*k:][:2*k]
					expected := float32(dotBF16Row(input[row*k:][:k], weights))
					actual := got[row*n+col]
					if math.Float32bits(actual) != math.Float32bits(expected) {
						t.Fatalf("row %d column %d: got bits %08x, want %08x", row, col, math.Float32bits(actual), math.Float32bits(expected))
					}
				}
			}

			input[(rows-1)*k+7] = math.Float32frombits(0xffc31234)
			if bf16DecodeMixedNative(input, raw, got, rows, n, k) {
				t.Fatal("mixed decode accepted a NaN result")
			}
			result, err := QMatMul(x, raw, BF16, n, k)
			if err != nil {
				t.Fatal(err)
			}
			for _, value := range result.Storage().F32()[(rows-1)*n:] {
				if math.Float32bits(value) != 0xffc31234 {
					t.Fatalf("portable fallback returned NaN bits %08x", math.Float32bits(value))
				}
			}
		})
	}
}
