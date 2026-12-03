//go:build darwin && cgo

package metal_test

import (
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

// Two consecutive split-key operations share recorder scratch. A second
// recorder can be encoded before the first one has been submitted.
func TestM2FlashMMPartitionedRows(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	const sq, sk, heads, kvHeads, dk = 65, 1603, 4, 2, 64
	const dm, kvDim = heads * dk, kvHeads * dk
	q, k, v := make([]float32, sq*dm), make([]float32, sk*kvDim), make([]float32, sk*kvDim)
	for i := range sq {
		for h := range heads {
			q[i*dm+h*dk] = float32(1+(i+h)%5) / 4
		}
	}
	for j := range sk {
		for h := range kvHeads {
			k[j*kvDim+h*dk] = float32((j+7*h)%23-11)/8 + float32(j/200)
			for d := range dk {
				v[j*kvDim+h*dk+d] = float32((j+3*h)%71-35+d) / 64
			}
		}
	}
	qb, kb, vb := profileBuffer(t, q), profileBuffer(t, k), profileBuffer(t, v)
	const guard = -319.25
	out := func() *metal.DeviceBuffer {
		x := make([]float32, sq*dm+dk)
		for i := range x {
			x[i] = guard
		}
		return profileBuffer(t, x)
	}
	outputs := []*metal.DeviceBuffer{out(), out(), out()}
	first, err := metal.NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(first.Free)
	second, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(second.Free)
	scales := []float32{0.25, -0.5, 1.5}
	causal := []int{1, 0, 1}
	for i, rec := range []*metal.Recorder{first, first, second} {
		if err := rec.FlashMM(qb, kb, vb, outputs[i], sq, sk, dm, heads, kvHeads, causal[i], scales[i]); err != nil {
			t.Fatal(err)
		}
	}
	for _, rec := range []*metal.Recorder{second, first} {
		if err := rec.Commit(); err != nil {
			t.Fatal(err)
		}
	}
	for _, rec := range []*metal.Recorder{first, second} {
		if err := rec.Wait(); err != nil {
			t.Fatal(err)
		}
	}
	for n, buffer := range outputs {
		got := make([]float32, sq*dm+dk)
		if err := buffer.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for _, x := range got[sq*dm:] {
			if x != guard {
				t.Fatalf("output %d exceeded its final row", n)
			}
		}
		for i := range sq {
			end := sk
			if causal[n] != 0 {
				end = sk - sq + i + 1
			}
			for h := range heads {
				kv := h / (heads / kvHeads)
				var sum, weighted float64
				for j := range end {
					w := math.Exp(float64(q[i*dm+h*dk]) * float64(k[j*kvDim+kv*dk]) * float64(scales[n]))
					sum += w
					weighted += w * float64(v[j*kvDim+kv*dk])
				}
				for d := range dk {
					want := weighted/sum + float64(d)/64
					x := float64(got[i*dm+h*dk+d])
					if !(math.Abs(x-want) <= 3e-6) {
						t.Fatalf("output %d row %d head %d feature %d: got %.9g, want %.9g", n, i, h, d, x, want)
					}
				}
			}
		}
	}
}

// Short independent query blocks use the established matrix kernel. Trimming
// the key length to the block end preserves the absolute causal diagonal.
func TestM2SquareMHAPrefillOrder(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	const heads, kvHeads, dk = 4, 2, 64
	const dm, kvDim = heads * dk, kvHeads * dk
	for _, rows := range []int{32, 128, 129} {
		q := make([]float32, rows*dm)
		k, v := make([]float32, rows*kvDim), make([]float32, rows*kvDim)
		for i := range q {
			q[i] = float32(math.Sin(float64(i)*0.073) + 0.4*math.Cos(float64(i)*0.041))
		}
		for i := range k {
			k[i] = float32(math.Cos(float64(i) * 0.12))
			v[i] = float32(math.Sin(float64(i) * 0.038))
		}
		qb, kb, vb := profileBuffer(t, q), profileBuffer(t, k), profileBuffer(t, v)
		for _, causal := range []int{0, 1} {
			rec, err := metal.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			out := profileBuffer(t, make([]float32, len(q)))
			if err := rec.MHA(qb, kb, vb, out, rows, rows, dm, heads, kvHeads, dk, causal, 0, 0.125); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			rec.Free()
			got := make([]float32, len(q))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for lo := 0; lo < rows; lo += 23 {
				hi := min(lo+23, rows)
				n := hi - lo
				keys := rows
				if causal != 0 {
					keys = hi
				}
				block := profileBuffer(t, q[lo*dm:hi*dm])
				expected := profileBuffer(t, make([]float32, n*dm))
				ref, err := metal.NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				if err := ref.FlashMM(block, kb, vb, expected, n, keys, dm, heads, kvHeads, causal, 0.125); err != nil {
					t.Fatal(err)
				}
				if err := ref.Finish(); err != nil {
					t.Fatal(err)
				}
				ref.Free()
				want := make([]float32, n*dm)
				if err := expected.DownloadF32(want); err != nil {
					t.Fatal(err)
				}
				for i, value := range want {
					if math.Float32bits(value) != math.Float32bits(got[lo*dm+i]) {
						t.Fatalf("rows=%d causal=%d row=%d feature=%d: got %g, want %g", rows, causal, lo+i/dm, i%dm, got[lo*dm+i], value)
					}
				}
			}
		}
	}
}
