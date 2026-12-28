//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestPackedRouter(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const k, n = 2048, 256
	dense := make([]float32, k*n)
	packed := make([]float32, k*n/64*18)
	for col := range n {
		for block := range k / 64 {
			group := packed[(col*(k/64)+block)*18:]
			group[0] = float32(1+(block+col)%17) / 8192
			group[1] = -float32(113+block%19) * group[0]
			for i := 0; i < 64; i += 4 {
				var codes uint32
				for j := range 4 {
					row := block*64 + i + j
					code := byte((row*37 + col*13) ^ (row / 7))
					codes |= uint32(code) << (8 * j)
					dense[row*n+col] = float32(code)*group[0] + group[1]
				}
				group[2+i/4] = math.Float32frombits(codes)
			}
		}
	}
	upload := func(data []float32) *DeviceBuffer {
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	input := make([]float32, k)
	for i := range input {
		input[i] = float32(math.Sin(float64(i) * 0.31))
	}
	x, w, code := upload(input), upload(dense), upload(packed)
	got, want := upload(make([]float32, n)), upload(make([]float32, n))
	rec, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	r := decodeRecorder{rec}
	if err := r.MatMul(x, w, want, 1, k, n); err != nil {
		t.Fatal(err)
	}
	if err := r.Barrier(); err != nil {
		t.Fatal(err)
	}
	if used, err := r.PackedRouter(x, x, got); used || err == nil || !rec.pendingBarrier {
		t.Fatal("invalid router accepted or pending barrier lost")
	}
	if used, err := r.PackedRouter(x, code, got); !used || err != nil {
		t.Fatalf("used=%t, err=%v", used, err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	a, b := make([]float32, n), make([]float32, n)
	if err := got.DownloadF32(a); err != nil {
		t.Fatal(err)
	}
	if err := want.DownloadF32(b); err != nil {
		t.Fatal(err)
	}
	for i, v := range a {
		if math.Float32bits(v) != math.Float32bits(b[i]) {
			t.Fatalf("expert %d: packed %g, dense %g", i, v, b[i])
		}
	}
}
