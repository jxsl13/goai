//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

// TestRecorderMHAHeadWidths checks float32 recorder attention at the widest
// head its kernels support and that wider heads are rejected rather than
// computed from a truncated accumulator.
func TestRecorderMHAHeadWidths(t *testing.T) {
	if !Available() {
		t.Skip("no metal")
	}
	for _, dk := range []int{128, 256} {
		err := testRecorderMHA(t, dk)
		if dk <= 128 && err != nil {
			t.Fatalf("dk=%d: %v", dk, err)
		}
		if dk > 128 && err == nil {
			t.Fatalf("dk=%d: MHA accepted a head wider than its accumulator", dk)
		}
	}
}

// testRecorderMHA compares causal attention with a float64 reference. It
// returns the recording error, if any.
func testRecorderMHA(t *testing.T, dk int) error {
	t.Helper()
	const heads, kvHeads, seq = 4, 2, 9
	dm, kvDim := heads*dk, kvHeads*dk
	fill := func(n int, f float64) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(f*float64(i)+0.3)) * 0.5
		}
		return x
	}
	qh, kh, vh := fill(seq*dm, 0.31), fill(seq*kvDim, 0.17), fill(seq*kvDim, 0.11)
	scale := float32(1 / math.Sqrt(float64(dk)))
	want := make([]float32, seq*dm)
	for i := range seq {
		for h := range heads {
			kv := h / (heads / kvHeads)
			scores := make([]float64, i+1)
			peak := math.Inf(-1)
			for j := range scores {
				var s float64
				for c := range dk {
					s += float64(qh[i*dm+h*dk+c]) * float64(kh[j*kvDim+kv*dk+c])
				}
				scores[j] = s * float64(scale)
				peak = max(peak, scores[j])
			}
			var sum float64
			for j := range scores {
				scores[j] = math.Exp(scores[j] - peak)
				sum += scores[j]
			}
			for c := range dk {
				var acc float64
				for j, p := range scores {
					acc += p * float64(vh[j*kvDim+kv*dk+c])
				}
				want[i*dm+h*dk+c] = float32(acc / sum)
			}
		}
	}
	q, _ := NewDeviceBufferF32(qh)
	k, _ := NewDeviceBufferF32(kh)
	v, _ := NewDeviceBufferF32(vh)
	o, _ := NewDeviceBufferF32(make([]float32, seq*dm))
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	if err := r.MHA(q, k, v, o, seq, seq, dm, heads, kvHeads, dk, 1, 0, scale); err != nil {
		r.Free()
		return err
	}
	if err := r.Commit(); err != nil {
		t.Fatal(err)
	}
	if err := r.Wait(); err != nil {
		t.Fatal(err)
	}
	r.Free()
	got := make([]float32, seq*dm)
	if err := o.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); d > 1e-4 {
			t.Fatalf("dk=%d: output %d = %g, want %g", dk, i, got[i], want[i])
		}
	}
	return nil
}
