//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestSharedExpertAdd(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const width = 2048
	for rows := 1; rows < 32; rows++ {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			data := func(n, seed int) []float32 {
				x := make([]float32, n)
				for i := range x {
					x[i] = float32(math.Sin(float64(i*seed+i%11) * .103))
				}
				return x
			}
			upload := func(x []float32) *DeviceBuffer {
				b, err := NewDeviceBufferF32(x)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			n := rows * width
			in := upload(data(n, 3))
			gate := upload(data(width, 7))
			update := upload(data(n, 17))
			initial := data(n+width, 11)
			got, want := upload(initial), upload(initial)
			tmp := upload(make([]float32, rows))
			rec, err := NewConcurrentRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			r := decodeRecorder{rec}
			if err := r.MatMul(in, gate, tmp, rows, width, 1); err != nil {
				t.Fatal(err)
			}
			if err := r.Barrier(); err != nil {
				t.Fatal(err)
			}
			if err := r.Unary(tmp, tmp, gpudecode.UnarySigmoid); err != nil {
				t.Fatal(err)
			}
			if err := r.Barrier(); err != nil {
				t.Fatal(err)
			}
			if err := r.RowAxpy(want, update, tmp, rows, width); err != nil {
				t.Fatal(err)
			}
			if err := r.Barrier(); err != nil {
				t.Fatal(err)
			}
			if used, err := r.SharedExpertAdd(in, gate, update, got, rows, width); err != nil || !used {
				t.Fatalf("used=%t, err=%v", used, err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			a, b := make([]float32, len(initial)), make([]float32, len(initial))
			if err := got.DownloadF32(a); err != nil {
				t.Fatal(err)
			}
			if err := want.DownloadF32(b); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(a[n:], initial[n:]) {
				t.Fatal("overwrote the inactive row")
			}
			for i, x := range a[:n] {
				if x != b[i] {
					t.Fatalf("element %d: fused %g, separate %g", i, x, b[i])
				}
			}
		})
	}
}

func TestSharedExpertAddFallback(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	rec, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	r := decodeRecorder{rec}
	if err := r.Barrier(); err != nil {
		t.Fatal(err)
	}
	for _, shape := range [][2]int{{1, 1024}, {32, 2048}} {
		if used, err := r.SharedExpertAdd(nil, nil, nil, nil, shape[0], shape[1]); err != nil || used || !rec.pendingBarrier {
			t.Fatalf("shape %v: used=%t barrier=%t err=%v", shape, used, rec.pendingBarrier, err)
		}
	}
	if used, err := r.SharedExpertAdd(nil, nil, nil, nil, 1, 2048); err == nil || used || !rec.pendingBarrier {
		t.Fatal("invalid buffers accepted or pending barrier lost")
	}
}
