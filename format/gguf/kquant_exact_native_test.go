//go:build arm64 || amd64

package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func checkKQuantNativePrefill(t *testing.T, run func([]float32, []float32, int, int, int, func([]float32, int)) bool) {
	t.Helper()
	t.Run("standard", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, run, 256, []int{64, 128, 256, 384, 512})
	})
	t.Run("partial", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, run, 512, []int{16, 17, 31, 65, 257, 513})
	})
	t.Run("wide", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, run, 8960, []int{64})
	})
}

func checkKQuantNativePrefillWidth(t *testing.T, run func([]float32, []float32, int, int, int, func([]float32, int)) bool, k int, batches []int) {
	t.Helper()
	const n = 160
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	for _, qt := range []QuantType{Q4_K, Q6_K} {
		raw, err := Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		rowBytes, err := byteSize(uint32(qt), k)
		if err != nil {
			t.Fatal(err)
		}
		decode := func(dst []float32, row int) {
			data := raw[row*rowBytes:][:rowBytes]
			if qt == Q4_K {
				dequantQ4_KInto(dst, data)
			} else {
				dequantQ6_KInto(dst, data)
			}
		}
		for _, rows := range batches {
			t.Run(fmt.Sprintf("%v/%d", qt, rows), func(t *testing.T) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(math.Cos(float64(i) * .89))
				}
				for _, nonfinite := range []bool{false, true} {
					if nonfinite {
						x.Storage().F32()[(rows-1)*k] = math.Float32frombits(0x7fc01234)
					}
					fast := make([]float32, rows*n)
					used := run(x.Storage().F32(), fast, rows, n, k, decode)
					if used == nonfinite {
						t.Fatalf("unexpected native dispatch %t (nonfinite=%t)", used, nonfinite)
					}
					if nonfinite {
						return
					}
					portable, err := QMatMul(x.Cast(tensor.F64), raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.EqualFunc(fast, portable.Storage().F32(), func(a, b float32) bool {
						return math.Float32bits(a) == math.Float32bits(b)
					}) {
						t.Fatalf("QMatMul changed output bits (nonfinite=%t)", nonfinite)
					}
				}
			})
		}
	}
}
