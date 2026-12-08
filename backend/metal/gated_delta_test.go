//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestGatedDelta128Chunks(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const tokens, keys, heads, width = 7, 3, 6, 128
	makeValues := func(n, seed int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(1+seed*i))) / 16
		}
		return x
	}
	q, k := makeValues(tokens*keys*width, 3), makeValues(tokens*keys*width, 7)
	v, state := makeValues(tokens*heads*width, 5), makeValues(heads*width*width, 11)
	g, b := makeValues(tokens*heads, 13), makeValues(tokens*heads, 17)
	for i := range g {
		g[i] += 0.8
		b[i] += 0.5
	}
	upload := func(x []float32) *DeviceBuffer {
		buf, err := NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Release)
		return buf
	}
	qb, kb, vb, gb, bb, sb, ob := upload(q), upload(k), upload(v), upload(g), upload(b), upload(state), upload(make([]float32, len(v)))
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.GatedDelta128(qb, kb, vb, gb, bb, sb, ob, 0, 3, keys, heads); err != nil {
		t.Fatal(err)
	}
	if err := r.Barrier(); err != nil {
		t.Fatal(err)
	}
	if err := r.GatedDelta128(qb, kb, vb, gb, bb, sb, ob, 3, tokens-3, keys, heads); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(v))
	for tkn := range tokens {
		for h := range heads {
			pos := tkn*heads + h
			qoff := (tkn*keys + h%keys) * width
			for j := range width {
				row := state[(h*width+j)*width : (h*width+j+1)*width]
				var pred float64
				for i := range row {
					row[i] *= g[pos]
					pred += float64(row[i]) * float64(k[qoff+i])
				}
				delta := (v[pos*width+j] - float32(pred)) * b[pos]
				var sum float64
				for i := range row {
					row[i] += k[qoff+i] * delta
					sum += float64(row[i]) * float64(q[qoff+i])
				}
				want[pos*width+j] = float32(sum)
			}
		}
	}
	for _, tc := range []struct {
		name string
		buf  *DeviceBuffer
		want []float32
	}{{"output", ob, want}, {"state", sb, state}} {
		got := make([]float32, len(tc.want))
		if err := tc.buf.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, y := range tc.want {
			if !(math.Abs(float64(got[i]-y)) < 1e-6) {
				t.Fatalf("%s[%d]=%g want %g", tc.name, i, got[i], y)
			}
		}
	}
}

func TestGatedDelta128Validation(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	dst, err := NewDeviceBufferF32(make([]float32, 128*128))
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Release()
	input, err := NewDeviceBufferF32(make([]float32, 128))
	if err != nil {
		t.Fatal(err)
	}
	defer input.Release()
	result, err := NewDeviceBufferF32(make([]float32, 128))
	if err != nil {
		t.Fatal(err)
	}
	defer result.Release()
	for _, tc := range [][4]int{{0, 0, 1, 1}, {-1, 1, 1, 1}, {0, 1, 0, 1}, {0, 1, 2, 3}, {math.MaxInt, 1, 1, 1}, {0, math.MaxInt, 1, 1}, {0, 1, 1, math.MaxInt}, {1, 1, 1, 1}} {
		if r.GatedDelta128(input, input, input, input, input, dst, result, tc[0], tc[1], tc[2], tc[3]) == nil {
			t.Fatalf("accepted dimensions %v", tc)
		}
	}
	if r.GatedDelta128(input, input, input, input, input, dst, dst, 0, 1, 1, 1) == nil {
		t.Fatal("accepted aliased state and output")
	}
	if r.GatedDelta128(input, input, input, input, input, input, dst, 0, 1, 1, 1) == nil {
		t.Fatal("accepted undersized state")
	}
}
