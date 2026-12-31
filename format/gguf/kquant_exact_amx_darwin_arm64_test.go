package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestKQuantAMXPrefillMatchesPortable(t *testing.T) {
	const n, k = 160, 256
	if !bf16amx.Eligible(32, n, k) {
		t.Skip("requires physical M2 AMX")
	}
	t.Run("short", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, quantDecodeExactAMX, 512, []int{16, 17, 31})
	})
	t.Run("partial", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, quantDecodeExactAMX, 6656, []int{4, 7, 15, 16})
	})
	t.Run("wide", func(t *testing.T) {
		checkKQuantNativePrefillWidth(t, quantDecodeExactAMX, 8960, []int{64, 257})
	})
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	for _, qt := range []QuantType{Q4_K, Q6_K} {
		raw, err := Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		for _, rows := range []int{32, 63, 128, 257, 384} {
			t.Run(fmt.Sprintf("%v/%d", qt, rows), func(t *testing.T) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(math.Cos(float64(i) * .89))
				}
				for _, nonfinite := range []bool{false, true} {
					if nonfinite {
						x.Storage().F32()[(rows-1)*k] = math.Float32frombits(0x7fc01234)
					}
					fast, err := QMatMul(x, raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					portable, err := QMatMul(x.Cast(tensor.F64), raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.EqualFunc(fast.Storage().F32(), portable.Storage().F32(), func(a, b float32) bool {
						return math.Float32bits(a) == math.Float32bits(b)
					}) {
						t.Fatalf("QMatMul changed output bits (nonfinite=%t)", nonfinite)
					}
				}
			})
		}
	}
}
