//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"
)

func TestResidentWeightCacheLifetime(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const rows, k, n = 64, 256, 512
	raw := mixedQGroupRaw(qtQ4_K, n, k, 17)
	upload := func() *ResidentQWeight {
		w, err := uploadResident(raw, qtQ4_K, n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { w.Close() })
		return w
	}
	data := make([]float32, rows*k)
	for i := range data {
		data[i] = float32(math.Sin(float64(i)*0.07)) / 256
	}
	x, err := NewDeviceBufferF32(data)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	o, err := NewDeviceBufferF32(make([]float32, rows*n))
	if err != nil {
		t.Fatal(err)
	}
	defer o.Release()
	record := func(w *ResidentQWeight, o *DeviceBuffer) *Recorder {
		t.Helper()
		r, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		if err = r.QMatMulResident(x, w, o, rows); err != nil {
			r.Free()
			t.Fatal(err)
		}
		return r
	}
	finish := func(r *Recorder, o *DeviceBuffer) []float32 {
		t.Helper()
		defer r.Free()
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		v := make([]float32, rows*n)
		if err := o.DownloadF32(v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	// With the cache off, batches decode in place rather than through the
	// cached binary16 expansion, so the reference comes from another weight.
	SetWeightCacheGB(0)
	SetWeightCacheGB(1)
	t.Cleanup(func() { SetWeightCacheGB(0); SetWeightCacheGB(4) })
	ref := upload()
	want := finish(record(ref, o), o)
	ref.Close()
	w := upload()
	record(w, o).Free()
	got := finish(record(w, o), o)
	if !slices.Equal(got, want) {
		t.Errorf("retry after discarding the first expansion produced %g, want %g", got[0], want[0])
	}
	if _, _, bytes := WeightCacheStats(); bytes != k*n*2 {
		t.Fatalf("resident bytes %g, want %d", bytes, k*n*2)
	}
	w.Close()
	if _, _, bytes := WeightCacheStats(); bytes != 0 {
		t.Errorf("closed weight retains %g cache bytes", bytes)
	}
	// Two unsubmitted recorders both need a valid expansion. Submit in
	// reverse order and close the Go owner while its commands still exist.
	secondOutput, err := NewDeviceBufferF32(make([]float32, rows*n))
	if err != nil {
		t.Fatal(err)
	}
	defer secondOutput.Release()
	next := upload()
	a, b := record(next, o), record(next, secondOutput)
	if err := next.Close(); err != nil {
		t.Fatal(err)
	}
	if got := finish(b, secondOutput); !slices.Equal(got, want) {
		t.Fatal("second recorder read an unfinished expansion")
	}
	if got := finish(a, o); !slices.Equal(got, want) {
		t.Fatal("closing the weight invalidated a recorded expansion")
	}
	if _, _, bytes := WeightCacheStats(); bytes != 0 {
		t.Fatalf("completion restored a closed weight: %g bytes", bytes)
	}
}
