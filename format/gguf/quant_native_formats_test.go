package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQuantNativePrefillFormats(t *testing.T) {
	const rows, columns, features = 33, 128, 512
	x := tensor.New(tensor.F32, tensor.Shape{rows, features})
	values := x.Storage().F32()
	for i := range values {
		values[i] = float32(math.Sin(float64(i) * .63))
	}
	last := values[len(values)-1]

	formats := []QuantType{
		TQ1_0, TQ2_0, Q1_0, Q8_0, Q4_0, Q4_1,
		Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, MXFP4,
		IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M,
	}
	for _, qt := range formats {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			rowBytes, err := byteSize(uint32(qt), features)
			if err != nil {
				t.Fatal(err)
			}
			raw := make([]byte, columns*rowBytes)
			for i := range raw {
				// Six-bit byte patterns keep scale halfwords finite while
				// exercising varied quant fields, including read-only formats.
				raw[i] = byte((i*37 + i/29) & 63)
			}
			for _, nonfinite := range []bool{false, true} {
				if nonfinite {
					values[len(values)-1] = math.Float32frombits(0x7fc01234)
				}
				got, err := QMatMul(x, raw, qt, columns, features)
				if err != nil {
					t.Fatal(err)
				}
				want, err := QMatMul(x.Cast(tensor.F64), raw, qt, columns, features)
				if err != nil {
					t.Fatal(err)
				}
				values[len(values)-1] = last
				if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool {
					return math.Float32bits(a) == math.Float32bits(b)
				}) {
					t.Fatalf("QMatMul changed portable output bits (nonfinite=%t)", nonfinite)
				}
			}
		})
	}
}
