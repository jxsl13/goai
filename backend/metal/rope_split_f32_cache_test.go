//go:build darwin && cgo

package metal_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestRoPEPairSplitF32CacheOffset(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const rows, hq, hk, hd = 17, 9, 3, 64
	const qDim, kvDim = hq * hd, hk * hd
	const offQ, offK, offV = 1, 2 + qDim, 3 + qDim + kvDim
	const stride = offV + kvDim + 2
	const pos, cacheOff = 41, 7*kvDim + 3
	data := func(n int, offset float64) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*.07 + offset))
		}
		return x
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	source := profileBuffer(t, data(rows*stride, .2))
	inv := profileBuffer(t, data(hd/2, .1))
	wantQ := profileBuffer(t, make([]float32, rows*qDim))
	wantK := profileBuffer(t, make([]float32, rows*kvDim))
	wantV := profileBuffer(t, make([]float32, rows*kvDim))
	r, err := metal.NewRecorder()
	check(err)
	defer r.Free()
	check(r.RoPEPairSplit(source, inv, wantQ, wantK, wantV, rows, stride, hq, offQ, hk, offK, hd, hd/2, offV, kvDim, pos, 1.25))
	check(r.Finish())
	initial := data(cacheOff+rows*kvDim+31, 1.1)
	gotQ := profileBuffer(t, make([]float32, rows*qDim))
	kCache, vCache := profileBuffer(t, initial), profileBuffer(t, initial)
	concurrent, err := metal.NewConcurrentRecorder()
	check(err)
	defer concurrent.Free()
	// The rotary source is produced by a preceding dispatch in this recorder.
	copied := profileBuffer(t, make([]float32, rows*stride))
	check(concurrent.Copy2D(source, 0, stride, copied, 0, stride, rows, stride))
	check(concurrent.Barrier())
	check(concurrent.RoPEPairSplitF32KV(copied, inv, gotQ, kCache, vCache, rows, stride, hq, offQ, hk, offK, hd, hd/2, offV, kvDim, pos, cacheOff, 1.25))
	check(concurrent.Finish())
	read := func(b *metal.DeviceBuffer) []float32 {
		t.Helper()
		x := make([]float32, b.Len())
		check(b.DownloadF32(x))
		return x
	}
	if !slices.Equal(read(gotQ), read(wantQ)) {
		t.Fatal("query rotation differs from the scratch output")
	}
	for _, pair := range [][2]*metal.DeviceBuffer{{kCache, wantK}, {vCache, wantV}} {
		got := read(pair[0])
		want := slices.Clone(initial)
		copy(want[cacheOff:], read(pair[1]))
		if !slices.Equal(got, want) {
			t.Fatal("cache append differs or changed the prefix or suffix")
		}
	}
	bad, err := metal.NewRecorder()
	check(err)
	defer bad.Free()
	for _, offset := range []int{-1, len(initial), math.MaxInt} {
		if err := bad.RoPEPairSplitF32KV(source, inv, gotQ, kCache, vCache, rows, stride, hq, offQ, hk, offK, hd, hd/2, offV, kvDim, pos, offset, 1); err == nil {
			t.Fatalf("invalid cache offset %d accepted", offset)
		}
	}
}
