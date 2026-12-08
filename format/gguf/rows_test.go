package gguf

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestGatherRowsF32(t *testing.T) {
	const rows, width = 3, 256
	ids := []int{2, 0, 2, 1}
	for _, ggType := range []uint32{
		tF32, tF16, tBF16, tQ8_0, tQ4_0, tQ4_1, tQ2_K, tQ3_K, tQ4_K, tQ5_K, tQ6_K,
		tIQ2_XXS, tIQ2_XS, tIQ2_S, tIQ3_XXS, tIQ3_S, tIQ4_NL, tIQ4_XS, tIQ1_S, tIQ1_M,
		tMXFP4, tQ1_0, tTQ1_0, tTQ2_0,
	} {
		t.Run(strconv.FormatUint(uint64(ggType), 10), func(t *testing.T) {
			n, err := byteSize(ggType, rows*width)
			if err != nil {
				t.Fatal(err)
			}
			raw := make([]byte, n+1)[1:]
			for i := range raw {
				raw[i] = byte(7 + i%29)
			}
			table := QuantTensor{GGType: ggType, Shape: tensor.Shape{rows, width}, Data: raw}
			full, err := table.Dequantize()
			if err != nil {
				t.Fatal(err)
			}
			reference := full.Storage().F32()
			dst := make([]float32, len(ids)*width)
			if err := table.GatherRowsF32(dst, ids); err != nil {
				t.Fatal(err)
			}
			for i, row := range ids {
				for j, x := range dst[i*width : (i+1)*width] {
					if math.Float32bits(x) != math.Float32bits(reference[row*width+j]) {
						t.Fatalf("row %d, feature %d: %g, want %g", row, j, x, reference[row*width+j])
					}
				}
			}
			if allocs := testing.AllocsPerRun(10, func() {
				if err := table.GatherRowsF32(dst, ids); err != nil {
					t.Fatal(err)
				}
			}); allocs != 0 {
				t.Fatalf("gather allocated %g objects", allocs)
			}
		})
	}
}

func TestGatherRowsF32Validation(t *testing.T) {
	table := QuantTensor{GGType: tIQ4_NL, Shape: tensor.Shape{2, 32}, Data: make([]byte, 36)}
	for _, tc := range []struct {
		table QuantTensor
		ids   []int
	}{
		{table, []int{0, 2}},
		{table, []int{0, -1}},
		{table, []int{0}},
		{QuantTensor{GGType: tIQ4_NL, Shape: tensor.Shape{2, 32}, Data: table.Data[:35]}, []int{1, 0}},
		{QuantTensor{GGType: tIQ4_NL, Shape: tensor.Shape{2, 16}, Data: table.Data}, []int{0, 0, 0, 1}},
		{QuantTensor{GGType: 999, Shape: table.Shape, Data: table.Data}, []int{0, 1}},
		{QuantTensor{Shape: tensor.Shape{64}, Data: table.Data}, []int{1, 0}},
	} {
		dst := make([]float32, 64)
		for i := range dst {
			dst[i] = 1234
		}
		before := slices.Clone(dst)
		if err := tc.table.GatherRowsF32(dst, tc.ids); err == nil || !slices.Equal(dst, before) {
			t.Fatalf("invalid input accepted or output changed: %v, %v", tc.table.Shape, tc.ids)
		}
	}
	if err := table.GatherRowsF32(nil, nil); err != nil {
		t.Fatal(err)
	}
}

func TestIQ4NLRowDecodeAllHalfScales(t *testing.T) {
	// Offset the encoded block and destination to cover an unaligned row.
	raw := make([]byte, iq4nlBlockSize+1)[1:]
	for i := range 16 {
		raw[2+i] = byte(i) | byte(15-i)<<4
	}
	var want [blockElems]float32
	var guarded [blockElems + 2]float32
	guarded[0], guarded[len(guarded)-1] = 1234, -1234
	dst := guarded[1 : len(guarded)-1]
	for scale := range 1 << 16 {
		raw[0], raw[1] = byte(scale), byte(scale>>8)
		dequantIQ4NLScalarInto(want[:], raw)
		dequantIQ4_NLInto(dst, raw)
		for j := range dst {
			if math.Float32bits(want[j]) != math.Float32bits(dst[j]) {
				t.Fatalf("scale %#x feature %d: bits %#x, want %#x", scale, j, math.Float32bits(dst[j]), math.Float32bits(want[j]))
			}
		}
	}
	if guarded[0] != 1234 || guarded[len(guarded)-1] != -1234 {
		t.Fatal("IQ4_NL decoder wrote outside the selected row")
	}
}

func TestQ8RowDecodeAllHalfScales(t *testing.T) {
	// Odd input alignment also occurs for views into caller-owned buffers.
	raw := make([]byte, 34+1)[1:]
	for i := range blockElems {
		raw[2+i] = byte(i * 17)
	}
	var guarded [blockElems + 2]float32
	guarded[0], guarded[len(guarded)-1] = 1234, -1234
	dst := guarded[1 : len(guarded)-1]
	for scale := range 1 << 16 {
		raw[0], raw[1] = byte(scale), byte(scale>>8)
		dequantQ8_0Into(dst, raw)
		d := f16ToF32(uint16(scale))
		for i, got := range dst {
			want := d * float32(int8(raw[2+i]))
			if math.Float32bits(want) != math.Float32bits(got) {
				t.Fatalf("scale %#x feature %d: bits %#x, want %#x", scale, i, math.Float32bits(got), math.Float32bits(want))
			}
		}
	}
	if guarded[0] != 1234 || guarded[len(guarded)-1] != -1234 {
		t.Fatal("Q8_0 decoder wrote outside the selected row")
	}
}
