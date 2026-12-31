//go:build darwin && !purego

package classic

import (
	"math"
	"testing"
)

func TestKNNCommon16(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires ARM dot products")
	}
	const guard = 0xdeadbeef
	for _, d := range []int{32, 64, 784, 1024} {
		row := make([]float64, d)
		for i := range row {
			row[i] = float64(i%253) - 126.5
		}
		dst := make([]uint32, d/4*knnTile)
		for i := range dst {
			dst[i] = guard
		}
		norm, residual := knnCommon16(&dst[7], &row[0], 0, 1, 0x1.8p52+knnZero, d/16)
		var want int32
		for i, v := range row {
			b, _ := knnByte(v)
			if got := byte(dst[i/4*knnTile+7] >> uint(8*(i%4))); got != b {
				t.Fatalf("d=%d feature=%d got %d want %d", d, i, got, b)
			}
			want += int32(b) * int32(b)
		}
		if norm != want || residual != float64(d)/4 {
			t.Fatalf("d=%d norm=%d want=%d residual=%g", d, norm, want, residual)
		}
		for i, v := range dst {
			if i%knnTile != 7 && v != guard {
				t.Fatalf("overwrote adjacent lane %d", i)
			}
		}
		for _, v := range []float64{127.5, -129, 256, -256, math.MaxFloat64, math.Inf(1), math.Inf(-1), math.NaN()} {
			for j := d - 16; j < d; j++ {
				old := row[j]
				row[j] = v
				_, residual = knnCommon16(&dst[7], &row[0], 0, 1, 0x1.8p52+knnZero, d/16)
				if residual <= float64(d)/4+pruneSlack {
					t.Fatalf("d=%d j=%d accepted %g", d, j, v)
				}
				row[j] = old
			}
		}
	}
}

func TestKNNCommonRetry(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires ARM dot products")
	}
	for _, d := range []int{32, 63, 64, 129, 784, 1024} {
		const n = 1024
		x, _ := knnGeometryData(n, d, "uniform")
		axis, center, scale, ok := knnEncodingRange(x, n/128)
		if !ok {
			t.Fatal("unexpected range")
		}
		p := &packedKNN{points: x, groups: (d + 3) / 4}
		if !p.tryCommonIndex(axis, center, scale) {
			t.Fatalf("d=%d expected common range", d)
		}
		for _, j := range []int{0, 15, d - 1} {
			old := x[n-1][j]
			for _, v := range []float64{4, math.Inf(1), math.NaN()} {
				x[n-1][j] = v
				axis, center, scale, _ := knnEncodingRange(x, n/128)
				p = &packedKNN{points: x, groups: (d + 3) / 4}
				if p.tryCommonIndex(axis, center, scale) {
					t.Fatalf("accepted outlier d=%d j=%d v=%g", d, j, v)
				}
				if v != 4 {
					if buildPackedIndex(x, 1) != nil {
						t.Fatalf("nonfinite input d=%d j=%d", d, j)
					}
					continue
				}
				first := &p.codes[0]
				p.allocate()
				if first != &p.codes[0] {
					t.Fatal("discarded reusable buffer")
				}
				// The final outlier forces repacking after partial words were written.
				idx := buildPackedIndex(x, 1)
				if idx == nil {
					t.Fatalf("d=%d missing fallback", d)
				}
				for pos, id := range idx.order {
					for f, feature := range x[id] {
						want, _ := knnByte((feature - idx.center[f]) * idx.scale)
						word := idx.codes[(pos/knnTile*idx.groups+f/4)*knnTile+pos%knnTile]
						if byte(word>>uint(8*(f%4))) != want {
							t.Fatalf("d=%d stale code row=%d feature=%d", d, id, f)
						}
					}
				}
			}
			x[n-1][j] = old
		}
	}
}
