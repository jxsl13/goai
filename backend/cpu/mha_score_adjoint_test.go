package cpu

import (
	"math"
	"testing"
)

func TestMHAScoreAdjointInterleavedExact(t *testing.T) {
	const seq, rows = 3072, 7
	geo := mhaGeo{sq: seq, sk: seq, dk: 64, causal: true, scale: .125}
	sb, got := make([]float32, rows*seq), make([]float32, rows*seq)
	for i := range sb {
		sb[i] = float32(i%173-86) / 512
		got[i] = float32(i%97-48) / 256
	}
	sb[seq+7] = math.Float32frombits(0x7fc00123)
	got[2*seq+9] = float32(math.Inf(1))
	sb[3*seq+13] = math.Float32frombits(1)
	got[4*seq+17] = math.Float32frombits(1 << 31)
	want := append([]float32(nil), got...)

	start := seq - rows
	for i := range rows {
		_, end := geo.bounds(start + i)
		p, da := sb[i*seq:][:end], want[i*seq:][:seq]
		var dot float64
		for j := range p {
			dot += float64(p[j]) * float64(da[j])
		}
		for j := range p {
			da[j] = float32(geo.scale * float64(p[j]) * (float64(da[j]) - dot))
		}
		clear(da[end:])
	}
	mhaScoreAdjointBand(sb, got, seq, geo, start, rows)
	for i, value := range got {
		expected := want[i]
		if math.IsNaN(float64(value)) && math.IsNaN(float64(expected)) {
			continue
		}
		if math.Float32bits(value) != math.Float32bits(expected) {
			t.Fatalf("adjoint element %d = %g, want %g", i, value, expected)
		}
	}
}
