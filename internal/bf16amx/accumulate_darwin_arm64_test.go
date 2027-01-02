package bf16amx

import (
	"math"
	"testing"
	"unsafe"
)

func TestTileF64Add(t *testing.T) {
	if !Available() {
		t.Skip("physical M2 AMX unavailable")
	}
	const k = 535
	aligned := func(n int) []float64 {
		data := make([]float64, n+32)
		offset := int((-uintptr(unsafe.Pointer(&data[0])) & 255) / 8)
		return data[offset:][:n]
	}
	a, b := aligned(k*16), aligned(k*32)
	for i := range a {
		a[i] = math.Sin(float64(i) * 0.71)
	}
	for i := range b {
		b[i] = math.Cos(float64(i) * 0.37)
	}
	for _, stride := range []int{32, 48} {
		got, want := aligned(stride*16), aligned(stride*16)
		for i := range got {
			got[i] = 123
			want[i] = 123
		}
		TileF64(&a[0], &b[0], &want[0], k, stride)
		TileF64(&a[0], &b[0], &got[0], 256, stride)
		TileF64Add(&a[256*16], &b[256*32], &got[0], 256, stride)
		TileF64Add(&a[512*16], &b[512*32], &got[0], k-512, stride)
		for i, v := range got {
			if math.Float64bits(v) != math.Float64bits(want[i]) {
				t.Fatalf("stride %d at %d got %x want %x", stride, i, v, want[i])
			}
		}
	}
}

func TestDequantizedPartialTile(t *testing.T) {
	if !Available() {
		t.Skip("physical M2 AMX unavailable")
	}
	for _, shape := range [][3]int{{3, 4096, 256}, {8, 2048, 2048}, {4, 4096, 128}, {4, 4095, 512}, {4, 128, 8193}} {
		if Dequantized(nil, nil, shape[0], shape[1], shape[2], nil, nil) {
			t.Fatalf("unexpected dispatch at %v", shape)
		}
	}
	parallel := func(n, _ int, run func(int, int)) { run(0, n) }
	for _, shape := range [][3]int{{4, 4096, 256}, {17, 128, 515}, {33, 128, 512}} {
		m, n, k := shape[0], shape[1], shape[2]
		x := make([]float32, m*k)
		for i := range x {
			x[i] = float32(i%37-18) / 13
		}
		y := make([]float32, m*n)
		decode := func(row []float32, col int) {
			for i := range row {
				row[i] = float32((col+i)%19-9) / 7
			}
		}
		if !Dequantized(x, y, m, n, k, parallel, decode) {
			t.Fatalf("no dispatch at %v", shape)
		}
		w := make([]float32, k)
		for c := range n {
			decode(w, c)
			for r := range m {
				var sum float64
				for i, v := range w {
					sum += float64(x[r*k+i]) * float64(v)
				}
				if got := y[r*n+c]; math.Float32bits(got) != math.Float32bits(float32(sum)) {
					t.Fatalf("%v [%d,%d] got %g want %g", shape, r, c, got, float32(sum))
				}
			}
		}
	}
}

// Compare the original column-at-a-time stores with the same transpose
// at two source strides. Decoding the source rows is outside this timing.
func BenchmarkDequantizedPanel(b *testing.B) {
	const k = 4096
	dst := make([]float64, k*columnTile)
	src := make([]float32, (k+16)*columnTile)
	for i := range src {
		src[i] = float32(i%43-21) / 17
	}
	b.Run("scalar", func(b *testing.B) {
		for b.Loop() {
			for c := range columnTile {
				for feature, v := range src[c*k:][:k] {
					dst[feature*columnTile+c] = float64(v)
				}
			}
		}
	})
	for _, tc := range []struct {
		name   string
		stride int
	}{{"contiguous", k}, {"padded", k + 16}} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				PackTransposeF32(&dst[0], &src[0], columnTile, k, tc.stride)
			}
		})
	}
}

func TestTransposePanelStride(t *testing.T) {
	const width, features, stride = 32, 132, 148
	src := make([]float32, width*stride+1)[1:]
	for i := range src {
		src[i] = math.Float32frombits(uint32(i) * 0x9e3779b9)
	}
	out := make([]float32, width*features+2)
	out[0], out[len(out)-1] = 1, 2
	transposePanel(&out[1], &src[0], width, features, stride)
	if out[0] != 1 || out[len(out)-1] != 2 {
		t.Fatal("panel overrun")
	}
	for row := range width {
		for col := range features {
			if math.Float32bits(out[1+col*width+row]) != math.Float32bits(src[row*stride+col]) {
				t.Fatalf("incorrect transpose at row %d feature %d", row, col)
			}
		}
	}
}

func TestNarrowF64(t *testing.T) {
	if !Available() {
		t.Skip("physical M2 AMX unavailable")
	}
	for _, width := range []int{8, 16} {
		for _, k := range []int{1, 3, 64, 127, 1024} {
			aligned := func(n int) []float64 {
				data := make([]float64, n+32)
				return alignBF16AMXF64(data, 256)[:n]
			}
			a, b := aligned(16*k), aligned(width*k)
			for i := range a {
				a[i] = math.Sin(float64(i) * 0.71)
			}
			for i := range b {
				b[i] = math.Cos(float64(i) * 0.37)
			}
			buf := aligned(16*width + 64)
			for i := range buf {
				buf[i] = 123
			}
			dst := buf[32:][:16*width]
			NarrowF64(&a[0], &b[0], &dst[0], k, width)
			for i := range 32 {
				if buf[i] != 123 || buf[len(buf)-1-i] != 123 {
					t.Fatalf("width %d k %d overran output", width, k)
				}
			}
			for i, v := range dst {
				var want float64
				for p := range k {
					want = math.FMA(a[p*16+i/width], b[p*width+i%width], want)
				}
				if math.Float64bits(v) != math.Float64bits(want) {
					t.Fatalf("width %d k %d cell %d got %g want %g", width, k, i, v, want)
				}
			}
		}
	}
}
