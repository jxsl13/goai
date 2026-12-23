//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/half"
)

func TestMLAStreamPrefill(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal counters")
	}
	t.Run("short", func(t *testing.T) { checkMLAStreamPrefill(t, 1793, 511) })
	t.Run("64K", func(t *testing.T) {
		if testing.Short() {
			t.Skip("long-cache float64 reference")
		}
		checkMLAStreamPrefill(t, 63489, 2047)
	})
}

// A key tile starts inside the append. Earlier queries must retain the
// weighted output they accumulated before that tile.
func checkMLAStreamPrefill(t *testing.T, pos, rows int) {
	const heads, rank, nope, rope = 16, 512, 128, 64
	const width = rank + rope
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	device := func(data []float32) *DeviceBuffer {
		b, e := NewDeviceBufferF32(data)
		check(e)
		t.Cleanup(b.Release)
		return b
	}
	host := func(n int, seed uint32) []float32 {
		x := make([]float32, n)
		for i := range x {
			seed = 1664525*seed + 1013904223
			x[i] = float32(int(seed>>26)-32) / 32
		}
		return x
	}
	qh := host(rows*heads*(nope+rope), 137)
	q := device(qh)
	compressed, latent := device(host(rows*width, 140)), device(host(rows*rank, 149))
	frequencies := make([]float32, rope/2)
	for i := range frequencies {
		frequencies[i] = float32(math.Pow(10000, -2*float64(i)/rope))
	}
	inv := device(frequencies)
	const div = float32(1.25)
	wk, wv := make([]float32, heads*nope*rank), make([]float32, heads*rank*nope)
	for h := range heads {
		for c := range nope {
			k := (13*h + 7*c) % rank
			wk[(h*nope+c)*rank+k] = 0.5
			wk[(h*nope+c)*rank+(k+31)%rank] = -0.25
			v := (11*h + 5*c) % rank
			wv[(h*rank+v)*nope+c] = 0.25
			wv[(h*rank+(v+27)%rank)*nope+c] = -0.5
		}
	}
	keyWeights, valueWeights := device(wk), device(wv)
	initCache := device(host((pos+rows+1)*width, 224))
	makeCache := func() *DeviceBuffer {
		b, e := NewDeviceBufferF16Zeros(initCache.Len())
		check(e)
		t.Cleanup(b.Release)
		return b
	}
	cache, wantCache := makeCache(), makeCache()
	rotated := device(qh)
	prepared := device(make([]float32, len(qh)))
	ref, e := NewRecorder()
	check(e)
	defer ref.Free()
	check(ref.CopyF32ToF16(initCache, 0, cache, 0, initCache.Len()))
	check(ref.CopyF32ToF16(initCache, 0, wantCache, 0, initCache.Len()))
	for h := range heads {
		check(ref.RoPEAt(rotated, inv, rotated, h*(nope+rope)+nope, rows, heads*(nope+rope), 1, rope, rope/2, pos, div))
	}
	check(ref.prepareMLALatents(q, compressed, latent, keyWeights, inv, device(make([]float32, rows*heads*width)), wantCache, rows, heads, nope, rope, rank, pos, div))
	check(ref.Finish())

	got := make([]float32, rows*heads*nope+1)
	for i := range got {
		got[i] = float32(math.NaN())
	}
	got[len(got)-1] = 321.5
	out := device(got)
	rec, e := NewProfilingRecorder(8 + 4*((pos+rows+511)/512))
	check(e)
	defer rec.Free()
	m := decodeRecorder{r: rec}
	const scale = float32(1.0 / 24)
	for _, factor := range []float32{-scale, scale} {
		used, e := m.StreamMLAPrefill(q, compressed, latent, keyWeights, valueWeights, inv, cache, prepared, out, rows, pos, div, factor)
		check(e)
		if !used {
			t.Fatal("streamed prefill unavailable")
		}
	}
	check(rec.Finish())
	trace, e := rec.Profile()
	check(e)
	count := 0
	for _, event := range trace.Events {
		if event.Label == "mla.stream.attention" {
			count++
		}
	}
	if count != 2*((pos+rows+511)/512) {
		t.Fatalf("expected one attention dispatch per cache tile on both calls, got %d", count)
	}
	raw := make([]byte, cache.ByteLen())
	want := make([]byte, len(raw))
	check(cache.DownloadBytesRange(0, raw))
	check(wantCache.DownloadBytesRange(0, want))
	if !slices.Equal(raw, want) {
		t.Fatal("streamed append changed compact cache bytes or the guard row")
	}
	qr, referenceQ := make([]float32, len(qh)), make([]float32, len(qh))
	check(prepared.DownloadF32(qr))
	check(rotated.DownloadF32(referenceQ))
	if !slices.Equal(qr, referenceQ) {
		t.Fatal("streamed query differs from independent RoPE rotation")
	}
	check(out.DownloadF32(got))
	if got[len(got)-1] != 321.5 {
		t.Fatal("overwrote output guard")
	}
	for _, x := range got[:len(got)-1] {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatal("nonfinite streamed output")
		}
	}
	latentAt := func(j, d int) float64 { return float64(half.WidenF16(binary.LittleEndian.Uint16(raw[2*(j*width+d):]))) }
	boundary := (pos/512+1)*512 - pos
	for _, r := range []int{0, (boundary-1)*heads + 3, boundary*heads + 7, rows*heads - 1} {
		h := r % heads
		end := pos + r/heads + 1
		weights := make([]float64, end)
		peak := math.Inf(-1)
		for j := range end {
			var dot float64
			for c := range nope {
				k := (13*h + 7*c) % rank
				dot += float64(qr[r*(nope+rope)+c]) * (.5*latentAt(j, k) - .25*latentAt(j, (k+31)%rank))
			}
			for c := range rope {
				dot += float64(qr[r*(nope+rope)+nope+c]) * latentAt(j, rank+c)
			}
			weights[j] = dot * float64(scale)
			peak = max(peak, weights[j])
		}
		var values [nope]float64
		var sum float64
		for j, x := range weights {
			p := math.Exp(x - peak)
			sum += p
			for c := range nope {
				v := (11*h + 5*c) % rank
				values[c] += p * (.25*latentAt(j, v) - .5*latentAt(j, (v+27)%rank))
			}
		}
		for c, x := range values {
			if delta := math.Abs(float64(got[r*nope+c]) - x/sum); delta > 2e-5 {
				t.Fatalf("row %d column %d: absolute error %g", r, c, delta)
			}
		}
	}
}
