//go:build darwin && cgo

package metal

import (
	"encoding/binary"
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

// Give every routed matrix the same constant weight. The top-eight
// probabilities sum to one, so the routed contribution is independent of
// the logits. The ninth projection must use its own sigmoid factor.
func TestMLX4SharedMoE(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const dim, hidden, experts = 2048, 512, 256
	upload := func(data []float32) *DeviceBuffer {
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	// A group has a BF16 scale and bias followed by eight code words.
	// Zero codes and bias 1/dim make each routed output SiLU(1)/4.
	data := make([]float32, experts*hidden*dim/64*9)
	for i := 0; i < len(data); i += 9 {
		data[i] = 1.0 / dim
	}
	storage := upload(data)
	bank := &residentMoE{dim: dim, hidden: hidden, experts: experts, gateType: qtMLX4, downType: qtMLX4}
	for i := range bank.handles {
		bank.handles[i] = storage.handle
	}
	dense := func(n, k int, code byte) *ResidentQWeight {
		raw := make([]byte, n*k/64*36)
		for i := 0; i < len(raw); i += 36 {
			binary.LittleEndian.PutUint16(raw[i:], uint16(math.Float32bits(1/float32(k))>>16))
			for j := 4; j < 36; j++ {
				raw[i+j] = code * 17
			}
		}
		w, err := (Backend{}).UploadQuant(raw, qtMLX4, n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { w.Close() })
		return w.(*ResidentQWeight)
	}
	gate, up, down := dense(hidden, dim, 2), dense(hidden, dim, 3), dense(dim, hidden, 1)
	ones := make([]float32, dim)
	for i := range ones {
		ones[i] = 1
	}
	input, logits := upload(ones), upload(make([]float32, experts))
	for _, score := range []float32{-10, 0, 2} {
		scalar := make([]float32, dim)
		scalar[dim-1] = score
		weights, out := upload(scalar), upload(ones)
		rec, err := NewConcurrentRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		r := decodeRecorder{rec}
		if used, err := r.MLX4SharedMoE(input, logits, out, weights, bank, gate, up, gate); used || err != nil {
			t.Fatalf("wrong down shape: used=%t err=%v", used, err)
		}
		if used, err := r.MLX4SharedMoE(input, logits, out, weights, bank, gate, up, down); !used || err != nil {
			t.Fatalf("used=%t err=%v", used, err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, dim)
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		want := 1 + 0.25/(1+math.Exp(-1)) + 6/(1+math.Exp(-2))/(1+math.Exp(-float64(score)))
		for i, x := range got {
			if !(math.Abs(float64(x)-want) < 1e-5) {
				t.Fatalf("score %g element %d got %g want %g", score, i, x, want)
			}
		}
	}
}
