//go:build amd64 || arm64

package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"testing"
)

func TestBF16NativeDecodeMatchesPortableBits(t *testing.T) {
	type nativeKernel struct {
		rows int
		run  func([]float32, []byte, []float32) bool
	}
	kernels := []nativeKernel{{1, bf16DecodeNative}, {4, bf16DecodeFourNative}}
	if runtime.GOARCH == "arm64" {
		kernels = append(kernels, nativeKernel{2, bf16DecodePairNative},
			nativeKernel{8, bf16DecodeEightNative})
	}
	for _, kernel := range kernels {
		for _, shape := range [][2]int{{14, 12}, {17, 12}, {20, 8192}, {260, 64}, {1025, 132}} {
			n, k := shape[0], shape[1]
			for _, nonfinite := range []bool{false, true} {
				t.Run(fmt.Sprintf("%dx%dx%d/nonfinite=%t", kernel.rows, n, k, nonfinite), func(t *testing.T) {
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
					x := make([]float32, kernel.rows*k)
					for i := range x {
						x[i] = float32((i*17)%137-68) / 64
					}
					if nonfinite {
						x[(kernel.rows-1)*k+7] = math.Float32frombits(0xffc31234)
					}

					got := make([]float32, kernel.rows*n)
					if !kernel.run(x, raw, got) {
						t.Fatal("BF16 decode did not use the native kernel")
					}
					for col := range n {
						weights := raw[col*k*2:][:k*2]
						var want [8]float64
						switch kernel.rows {
						case 1:
							want[0] = dotBF16Row(x, weights)
						case 2:
							want[0], want[1] = dotBF16Pair(x[:k], x[k:], weights)
						case 4:
							want[0], want[1], want[2], want[3] = dotBF16Four(x[:k], x[k:2*k], x[2*k:3*k], x[3*k:], weights)
						case 8:
							want[0], want[1], want[2], want[3], want[4], want[5], want[6], want[7] = dotBF16Eight(x, weights, k)
						}
						for row := range kernel.rows {
							actual := math.Float32bits(got[row*n+col])
							expected := math.Float32bits(float32(want[row]))
							if actual != expected {
								t.Fatalf("row %d column %d: got bits %08x, want %08x", row, col, actual, expected)
							}
						}
					}
				})
			}
		}
	}
}

func BenchmarkBF16DecodePartialTile(b *testing.B) {
	for _, rows := range []int{1, 2} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			benchQMatMulNK(b, rows, 260, 8192, BF16)
		})
	}
}
