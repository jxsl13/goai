//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func topKReference(x []float32, n, k int) []int {
	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}
	sort.Slice(indices, func(a, b int) bool {
		ai, bi := indices[a], indices[b]
		if x[ai] == x[bi] {
			return ai < bi
		}
		return x[ai] > x[bi]
	})
	return indices[:k]
}

func TestMetalResidentTopKN(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	for _, n := range []int{1, 31, 32, 33, 512, 32000, 128000} {
		rng := rand.New(rand.NewPCG(uint64(n)*131, 0x5eed))
		x := make([]float32, n+17) // exercise the first-n contract on an over-allocated buffer
		for i := range x {
			x[i] = float32(rng.NormFloat64())*7 + float32(i)*1e-6
		}
		buf, err := metal.NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range []int{1, 8, 40, 56, 64, 256} {
			if k > n {
				continue
			}
			gotIdx, gotVal, err := buf.TopKN(n, k)
			if err != nil {
				buf.Release()
				t.Fatalf("n=%d k=%d: %v", n, k, err)
			}
			intoIdx := make([]int32, k)
			intoVal := make([]float32, k)
			if err := buf.TopKNInto(n, intoIdx, intoVal); err != nil {
				buf.Release()
				t.Fatalf("TopKNInto n=%d k=%d: %v", n, k, err)
			}
			want := topKReference(x, n, k)
			for rank := range k {
				if int(gotIdx[rank]) != want[rank] || gotVal[rank] != x[want[rank]] {
					buf.Release()
					t.Fatalf("n=%d k=%d rank=%d: got (%d,%v), want (%d,%v)",
						n, k, rank, gotIdx[rank], gotVal[rank], want[rank], x[want[rank]])
				}
				if intoIdx[rank] != gotIdx[rank] || intoVal[rank] != gotVal[rank] {
					buf.Release()
					t.Fatalf("TopKNInto n=%d k=%d rank=%d: got (%d,%v), TopKN (%d,%v)",
						n, k, rank, intoIdx[rank], intoVal[rank], gotIdx[rank], gotVal[rank])
				}
			}
		}
		buf.Release()
	}
}

func TestMetalResidentTopKNTiesAndGuards(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	buf, err := metal.NewDeviceBufferF32([]float32{5, 2, 5, 4, 5, 100})
	if err != nil {
		t.Fatal(err)
	}
	idx, val, err := buf.TopKN(5, 3)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int32{0, 2, 4}; !equalInt32(idx, want) {
		t.Fatalf("tie order indices=%v, want %v", idx, want)
	}
	for i, v := range val {
		if v != 5 {
			t.Fatalf("tie value[%d]=%v, want 5", i, v)
		}
	}
	for _, tc := range []struct{ n, k int }{{0, 1}, {7, 1}, {5, 0}, {5, 6}, {5, 257}} {
		if _, _, err := buf.TopKN(tc.n, tc.k); err == nil {
			t.Fatalf("TopKN(%d,%d) unexpectedly succeeded", tc.n, tc.k)
		}
	}
	if err := buf.TopKNInto(5, make([]int32, 3), make([]float32, 2)); err == nil {
		t.Fatal("TopKNInto accepted mismatched destination lengths")
	}
	buf.Release()
	if _, _, err := buf.TopKN(1, 1); err == nil {
		t.Fatal("TopKN on released buffer unexpectedly succeeded")
	}

	half, err := metal.NewDeviceBufferF16Zeros(8)
	if err != nil {
		t.Fatal(err)
	}
	defer half.Release()
	if _, _, err := half.TopKN(8, 1); err == nil {
		t.Fatal("TopKN on f16 storage unexpectedly succeeded")
	}
}

func equalInt32(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func BenchmarkMetalResidentTopKN32K56(b *testing.B) {
	if !metal.Available() {
		b.Skip("Metal unavailable")
	}
	rng := rand.New(rand.NewPCG(32000, 0x5eed))
	x := make([]float32, 32000)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	buf, err := metal.NewDeviceBufferF32(x)
	if err != nil {
		b.Fatal(err)
	}
	defer buf.Release()
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, _, err := buf.TopKN(32000, 56); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMetalResidentTopKNInto32K56(b *testing.B) { benchMetalResidentTopKNInto32K(b, 56) }
func BenchmarkMetalResidentTopKNInto32K41(b *testing.B) { benchMetalResidentTopKNInto32K(b, 41) }

func benchMetalResidentTopKNInto32K(b *testing.B, k int) {
	if !metal.Available() {
		b.Skip("Metal unavailable")
	}
	rng := rand.New(rand.NewPCG(32000, 0x5eed))
	x := make([]float32, 32000)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	buf, err := metal.NewDeviceBufferF32(x)
	if err != nil {
		b.Fatal(err)
	}
	defer buf.Release()
	indices := make([]int32, k)
	values := make([]float32, k)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := buf.TopKNInto(32000, indices, values); err != nil {
			b.Fatal(err)
		}
	}
}

func TestMetalResidentArgmax(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	x := make([]float32, 37)
	for i := range x {
		x[i] = -9
	}
	x[3], x[22], x[36] = 8, 8, 100
	x[17] = math.Float32frombits(0x7f800001) // signaling NaN after the first element
	buf, err := metal.NewDeviceBufferF32(x)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	check := func(n, want int) {
		t.Helper()
		got, err := buf.ArgmaxN(n)
		if err != nil || got != want {
			t.Fatalf("ArgmaxN(%d) = %d, %v; want %d", n, got, err, want)
		}
	}
	check(4, 3)
	check(36, 3)
	check(len(x), 36)
	var rows [2]int32
	if err := buf.ArgmaxRowsInto(18, rows[:]); err != nil || rows != [2]int32{3, 4} {
		t.Fatalf("row argmax = %v, %v; want [3 4]", rows, err)
	}
	if err := buf.ArgmaxRowsInto(19, rows[:]); err == nil {
		t.Fatal("row argmax accepted a shape past the buffer")
	}
	x[0] = float32(math.NaN())
	if err := buf.UploadF32(x); err != nil {
		t.Fatal(err)
	}
	check(len(x), 0)
	if err := buf.ArgmaxRowsInto(18, rows[:]); err != nil || rows != [2]int32{0, 4} {
		t.Fatalf("row argmax with a leading NaN = %v, %v; want [0 4]", rows, err)
	}
	x[0], x[3], x[22], x[36] = -9, math.Float32frombits(1<<31), 0, -9
	if err := buf.UploadF32(x); err != nil {
		t.Fatal(err)
	}
	check(len(x), 3)
	if _, err := buf.ArgmaxN(len(x) + 1); err == nil {
		t.Fatal("argmax accepted a count past the buffer")
	}
}

func TestMetalTopKBlockBoundaries(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	// The initial heap contains NaNs. Later blocks have ties, a NaN
	// alongside a new maximum, and a final partial block.
	x := make([]float32, 99)
	for i := range x {
		x[i] = float32(math.NaN())
	}
	for i := 16; i < 64; i++ {
		x[i] = 3
	}
	x[69], x[80], x[95], x[97], x[98] = 5, 4, 4, 6, 100
	buf, err := metal.NewDeviceBufferF32(x)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	for _, tc := range []struct {
		n    int
		want []int32
	}{
		{64, []int32{16, 17, 18, 19, 20}},
		{96, []int32{69, 80, 95, 16, 17}},
		{98, []int32{97, 69, 80, 95, 16}},
	} {
		ids, values, err := buf.TopKN(tc.n, len(tc.want))
		if err != nil || !equalInt32(ids, tc.want) {
			t.Fatalf("n=%d: %v, want %v, err=%v", tc.n, ids, tc.want, err)
		}
		for i, id := range ids {
			if values[i] != x[id] {
				t.Fatalf("rank %d: score mismatch", i)
			}
		}
	}
}

func TestMetalTopKRowsInto(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	buf, err := metal.NewDeviceBufferF32([]float32{2, 7, 9, 7, 1, 5, 0, 5, 4, 0, 100})
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	ids, values := make([]int32, 6), make([]float32, 6)
	if err := buf.TopKRowsInto(5, 3, nil, ids, values); err != nil {
		t.Fatal(err)
	}
	if !equalInt32(ids, []int32{2, 1, 3, 0, 2, 3}) || !slices.Equal(values, []float32{9, 7, 7, 5, 5, 4}) {
		t.Fatalf("got %v %v", ids, values)
	}
	if err := buf.TopKRowsInto(5, 3, []int32{1}, ids, values); err == nil {
		t.Fatal("accepted incomplete greedy flags")
	}
	clear(ids)
	clear(values)
	if err := buf.TopKRowsInto(5, 3, []int32{0, 1}, ids, values); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int32{2, 1, 3, 0, 0, 0}) || !slices.Equal(values, []float32{9, 7, 7, 5, 0, 0}) {
		t.Fatalf("mixed rows: got %v %v", ids, values)
	}
	if err := buf.TopKRowsAt(1, 5, 3, nil, ids[:3], values[:3]); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids[:3], []int32{0, 2, 3}) || !slices.Equal(values[:3], []float32{5, 5, 4}) {
		t.Fatalf("second row: got %v %v", ids[:3], values[:3])
	}
	for _, first := range []int{-1, 2, math.MaxInt} {
		if err := buf.TopKRowsAt(first, 5, 3, nil, ids[:3], values[:3]); err == nil {
			t.Errorf("accepted first row %d", first)
		}
	}
	for _, tc := range []struct{ width, k, n, m int }{{5, 0, 6, 6}, {0, 1, 1, 1}, {5, 3, 5, 5}, {5, 3, 6, 5}, {5, 3, 0, 0}, {6, 3, 6, 6}, {5, 6, 6, 6}, {math.MaxInt, 3, 6, 6}} {
		if err := buf.TopKRowsInto(tc.width, tc.k, nil, ids[:tc.n], values[:tc.m]); err == nil {
			t.Errorf("accepted %+v", tc)
		}
	}
}

func TestMetalResidentArgmaxWideRows(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const rows, width = 17, 32771
	scores := make([]float32, rows*width)
	want := make([]int32, rows)
	for i := range want {
		row := scores[i*width : (i+1)*width]
		pos := width - 1 - i*1937
		row[pos], row[width-1] = 9, 9
		row[1] = float32(math.NaN())
		want[i] = int32(pos)
	}
	scores[width] = float32(math.NaN())
	want[1] = 0
	buf, err := metal.NewDeviceBufferF32(scores)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	got := make([]int32, rows)
	for _, n := range []int{1, 2, 8, rows} {
		for i := range got {
			got[i] = -1
		}
		if err := buf.ArgmaxRowsInto(width, got[:n]); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got[:n], want[:n]) {
			t.Fatalf("argmax of %d rows = %v, want %v", n, got[:n], want[:n])
		}
		for _, id := range got[n:] {
			if id != -1 {
				t.Fatal("argmax wrote past the requested rows")
			}
		}
	}
}

func BenchmarkMetalResidentArgmaxRows(b *testing.B) {
	if !metal.Available() {
		b.Skip("Metal unavailable")
	}
	for _, width := range []int{32768, 151936, 248320} {
		for _, rows := range []int{1, 2, 4, 8, 16, 64} {
			b.Run(fmt.Sprintf("%dx%d", rows, width), func(b *testing.B) {
				scores := make([]float32, rows*width)
				for i := range rows {
					scores[i*width+(i*7919+width/2)%width] = 1
				}
				buf, err := metal.NewDeviceBufferF32(scores)
				if err != nil {
					b.Fatal(err)
				}
				defer buf.Release()
				got := make([]int32, rows)
				b.ReportAllocs()
				b.SetBytes(int64(len(scores)) * 4)
				for b.Loop() {
					if err := buf.ArgmaxRowsInto(width, got); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
