//go:build arm64

package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

var dotQ4KRowSink, dotQ4KPairRowSink0, dotQ4KPairRowSink1 float64

func dotQ4KRowASMHeaderReference(row []float32, raw []byte, k int) float64 {
	var coeff [16]float32
	var acc float64
	for sb := 0; sb*qkK < k; sb++ {
		blk := raw[sb*q4kBlockSize : (sb+1)*q4kBlockSize]
		d := half.WidenF16(binary.LittleEndian.Uint16(blk[0:]))
		dmin := half.WidenF16(binary.LittleEndian.Uint16(blk[2:]))
		scales := blk[4:16]
		for pair := range 4 {
			is := pair * 2
			sc1, m1 := getScaleMinK4(is, scales)
			sc2, m2 := getScaleMinK4(is+1, scales)
			ci := pair * 4
			coeff[ci+0] = d * float32(sc1)
			coeff[ci+1] = dmin * float32(m1)
			coeff[ci+2] = d * float32(sc2)
			coeff[ci+3] = dmin * float32(m2)
		}
		acc += float64(dotQ4KBlockNeon(
			&row[sb*qkK], &blk[16], &coeff[0], &qKByteToF32Indexes[0],
		))
	}
	return acc
}

func TestDotQ4KBlockNeonKnownValue(t *testing.T) {
	x := [qkK]float32{}
	qs := [128]byte{}
	coeff := [16]float32{}
	for i := range x {
		x[i] = 1
	}
	for i := range qs {
		qs[i] = 1 // low nibble 1, high nibble 0
	}
	for pair := range 4 {
		coeff[pair*4+0] = 1
		coeff[pair*4+2] = 1
	}
	got := dotQ4KBlockNeon(&x[0], &qs[0], &coeff[0], &qKByteToF32Indexes[0])
	if got != 128 {
		t.Fatalf("dotQ4KBlockNeon = %v (%#08x), want 128", got, math.Float32bits(got))
	}
}

func TestDotQ4KPairRowASMMatchesIndependentASM(t *testing.T) {
	for _, k := range []int{256, 512, 2048, 4096} {
		x := make([]float32, k)
		w0 := make([]float32, k)
		w1 := make([]float32, k)
		for i := range k {
			x[i] = float32(math.Sin(float64(i) * 0.017))
			w0[i] = float32(math.Cos(float64(i) * 0.013))
			w1[i] = float32(math.Sin(float64(i)*0.023) + 0.03125)
		}
		raw0, raw1 := quantizeQ4_K(w0), quantizeQ4_K(w1)
		got0, got1 := dotQ4KPairRowASM(x, raw0, raw1, k)
		want0, want1 := dotQ4_KRowASM(x, raw0, k), dotQ4_KRowASM(x, raw1, k)
		if math.Float64bits(got0) != math.Float64bits(want0) || math.Float64bits(got1) != math.Float64bits(want1) {
			t.Fatalf("k=%d pair=(%016x,%016x), independent=(%016x,%016x)", k, math.Float64bits(got0), math.Float64bits(got1), math.Float64bits(want0), math.Float64bits(want1))
		}
	}
}

func TestDotQ4KRowASMArbitraryHeaders(t *testing.T) {
	const k = 2048
	x := make([]float32, k)
	raw := make([]byte, k/qkK*q4kBlockSize)
	state := uint64(0xd1b54a32d192ed03)
	next := func() byte {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		return byte(state)
	}
	for i := range x {
		x[i] = float32(math.Sin(float64(i) * 0.019))
	}
	for sb := 0; sb*qkK < k; sb++ {
		blk := raw[sb*q4kBlockSize : (sb+1)*q4kBlockSize]
		binary.LittleEndian.PutUint16(blk[0:], f32ToF16(float32(sb+1)/32))
		binary.LittleEndian.PutUint16(blk[2:], f32ToF16(float32(sb+3)/64))
		for i := 4; i < len(blk); i++ {
			blk[i] = next()
		}
	}
	got := dotQ4_KRowASM(x, raw, k)
	want := dotQ4KRowASMHeaderReference(x, raw, k)
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("bulk=%016x, helper=%016x", math.Float64bits(got), math.Float64bits(want))
	}
}

func TestDotQ4KPairRowASMArbitraryHeaders(t *testing.T) {
	const k = 2048
	x := make([]float32, k)
	raw0 := make([]byte, k/qkK*q4kBlockSize)
	raw1 := make([]byte, len(raw0))
	state := uint64(0x9e3779b97f4a7c15)
	next := func() byte {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		return byte(state)
	}
	for i := range x {
		x[i] = float32(math.Sin(float64(i) * 0.017))
	}
	for sb := 0; sb*qkK < k; sb++ {
		for _, raw := range [][]byte{raw0, raw1} {
			blk := raw[sb*q4kBlockSize : (sb+1)*q4kBlockSize]
			binary.LittleEndian.PutUint16(blk[0:], f32ToF16(float32(sb+1)/32))
			binary.LittleEndian.PutUint16(blk[2:], f32ToF16(float32(sb+3)/64))
			for i := 4; i < len(blk); i++ {
				blk[i] = next()
			}
		}
	}
	got0, got1 := dotQ4KPairRowASM(x, raw0, raw1, k)
	want0, want1 := dotQ4_KRowASM(x, raw0, k), dotQ4_KRowASM(x, raw1, k)
	if math.Float64bits(got0) != math.Float64bits(want0) || math.Float64bits(got1) != math.Float64bits(want1) {
		t.Fatalf("pair=(%016x,%016x), independent=(%016x,%016x)", math.Float64bits(got0), math.Float64bits(got1), math.Float64bits(want0), math.Float64bits(want1))
	}
}

func BenchmarkDotQ4KPairRowASM_K2048(b *testing.B) {
	const k = 2048
	x := make([]float32, k)
	w0 := make([]float32, k)
	w1 := make([]float32, k)
	for i := range k {
		x[i] = float32(math.Sin(float64(i) * 0.017))
		w0[i] = float32(math.Cos(float64(i) * 0.013))
		w1[i] = float32(math.Sin(float64(i)*0.023) + 0.03125)
	}
	raw0, raw1 := quantizeQ4_K(w0), quantizeQ4_K(w1)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		dotQ4KPairRowSink0, dotQ4KPairRowSink1 = dotQ4KPairRowASM(x, raw0, raw1, k)
	}
}

func BenchmarkDotQ4KRowASM_K2048(b *testing.B) {
	const k = 2048
	x := make([]float32, k)
	w := make([]float32, k)
	for i := range k {
		x[i] = float32(math.Sin(float64(i) * 0.017))
		w[i] = float32(math.Cos(float64(i) * 0.013))
	}
	raw := quantizeQ4_K(w)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		dotQ4KRowSink = dotQ4_KRowASM(x, raw, k)
	}
}

func TestQ4KTwoInputs(t *testing.T) {
	for _, n := range []int{19, 129} {
		t.Run(fmt.Sprint(n), func(t *testing.T) { checkQ4KTwoInputs(t, n) })
	}
}

func checkQ4KTwoInputs(t *testing.T, n int) {
	t.Helper()
	const k = 2048
	w := tensor.FromFloat32(tensor.Shape{n * k}, benchF32(n*k))
	raw, err := Quantize(w, Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	x := tensor.FromFloat32(tensor.Shape{2, k}, benchF32(2*k))
	got, err := QMatMulF32(x, raw, Q4_K, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		row := tensor.FromFloat32(tensor.Shape{1, k}, x.Storage().F32()[i*k:(i+1)*k])
		want, err := QMatMul(row, raw, Q4_K, n, k)
		if err != nil {
			t.Fatal(err)
		}
		for j, v := range want.Storage().F32() {
			if math.Float32bits(got.Storage().F32()[i*n+j]) != math.Float32bits(v) {
				t.Fatalf("row %d column %d: got %g want %g", i, j, got.Storage().F32()[i*n+j], v)
			}
		}
	}
	x.Storage().F32()[k] = math.Float32frombits(0xffc12345)
	got, err = QMatMulF32(x, raw, Q4_K, n, k)
	if err != nil {
		t.Fatal(err)
	}
	exact, err := QMatMul(x, raw, Q4_K, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for j, v := range exact.Storage().F32() {
		if math.Float32bits(got.Storage().F32()[j]) != math.Float32bits(v) {
			t.Fatalf("nonfinite fallback differs at %d", j)
		}
	}
}

func BenchmarkQ4KTwoInputs(b *testing.B) {
	for _, shape := range [][2]int{{512, 2048}, {2048, 512}} {
		n, k := shape[0], shape[1]
		raw, err := Quantize(tensor.FromFloat32(tensor.Shape{n, k}, benchF32(n*k)), Q4_K)
		if err != nil {
			b.Fatal(err)
		}
		x := tensor.FromFloat32(tensor.Shape{2, k}, benchF32(2*k))
		b.Run(fmt.Sprintf("%dx%d", n, k), func(b *testing.B) {
			b.Run("two_rows", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := QMatMulF32(x, raw, Q4_K, n, k); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("independent", func(b *testing.B) {
				input := x.Storage().F32()
				rows := [2]*tensor.Tensor{tensor.FromFloat32(tensor.Shape{1, k}, input[:k]), tensor.FromFloat32(tensor.Shape{1, k}, input[k:])}
				b.ReportAllocs()
				for b.Loop() {
					for _, row := range rows {
						if _, err := QMatMulF32(row, raw, Q4_K, n, k); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		})
	}
}
