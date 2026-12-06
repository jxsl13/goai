package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

func TestBF16NativeX86DecodeMatchesPortableBits(t *testing.T) {
	for _, dims := range [][2]int{{17, 12}, {1025, 132}} {
		n, k := dims[0], dims[1]
		for _, nonfinite := range []bool{false, true} {
			t.Run(fmt.Sprintf("%dx%d/nonfinite=%t", n, k, nonfinite), func(t *testing.T) {
				raw := make([]byte, n*k*2)
				for col := range n {
					for feature := range k {
						bits := uint16(0x3900 + (col*23+feature*19)%2048)
						if (col+feature)%2 == 0 {
							bits |= 0x8000
						}
						if nonfinite && col%5 == 0 && feature == 3 {
							bits = 0x7fc0 + uint16(col%64)
						}
						binary.LittleEndian.PutUint16(raw[(col*k+feature)*2:], bits)
					}
				}
				x := make([]float32, k)
				for i := range x {
					x[i] = float32((i*17)%137-68) / 64
				}
				got := make([]float32, n)
				if !bf16DecodeNative(x, raw, got) {
					t.Fatal("BF16 decode did not use the amd64 kernel")
				}
				for col, actual := range got {
					expected := float32(dotBF16Row(x, raw[col*k*2:][:k*2]))
					if math.Float32bits(actual) != math.Float32bits(expected) {
						t.Fatalf("column %d: got bits %08x, want %08x", col, math.Float32bits(actual), math.Float32bits(expected))
					}
				}
			})
		}
	}
}
