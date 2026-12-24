//go:build darwin && cgo && arm64

package metal

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Two feed-forward layers that share their gate and up channels with the
// CPU give the residuals of the all-Metal kernels, when the second layer
// reads the first one's result and when recorders reuse the CPU's buffers.
func TestCPUPrefillMatchesMetal(t *testing.T) {
	if (Backend{}).NewCPUPrefill() == nil || !SupportsPackedSwiGLU() {
		t.Skip("requires the M2 Pro half-precision prefill kernels")
	}
	// The GPU has to wait even when the CPU takes longer than usual.
	pool := &cpuPrefill{spare: make(chan [2]*DeviceBuffer, 2), run: func(j cpuFFNJob) error {
		time.Sleep(20 * time.Millisecond)
		return j.run()
	}}
	setup := func(r decodeRecorder) { r.shareWithCPU(pool) }
	const rows, width, hidden = 512, 2048, 2560
	rng := rand.New(rand.NewPCG(5, 17))
	values := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = (2*rng.Float32() - 1) * scale
		}
		return v
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "ffn.gguf")
	f, err := os.Create(path)
	check(err)
	check(gguf.WriteQuantized(f, &gguf.File{Version: 3, Tensors: map[string]*tensor.Tensor{
		"gate": tensor.WrapFloat32(tensor.Shape{hidden, width}, values(hidden*width, .125)),
		"up":   tensor.WrapFloat32(tensor.Shape{hidden, width}, values(hidden*width, .125)),
		"down": tensor.WrapFloat32(tensor.Shape{width, hidden}, values(width*hidden, .125)),
	}}, map[string]gguf.QuantType{"gate": gguf.Q4_K, "up": gguf.Q4_K, "down": gguf.Q6_K}))
	info, err := f.Stat()
	check(err)
	page := int64(os.Getpagesize())
	check(f.Truncate((info.Size() + page - 1) / page * page))
	check(f.Close())
	model, err := gguf.OpenRawModel(path)
	check(err)
	defer model.Close()
	weight := func(name string) *mappedDecodeWeight {
		w, err := Backend{}.MapDecodeWeight(model, name)
		check(err)
		t.Cleanup(func() { w.Close() })
		return w.(*mappedDecodeWeight)
	}
	gate, up, down := weight("gate"), weight("up"), weight("down")
	activations := values(rows*width, 1)
	run := func(shared bool, rows int, scale float32) []float32 {
		t.Helper()
		data := make([]float32, len(activations))
		for i, v := range activations {
			data[i] = v * scale
		}
		x, err := NewDeviceBufferF32(data)
		check(err)
		defer x.Release()
		y, err := NewDeviceBufferF32(make([]float32, len(data)))
		check(err)
		defer y.Release()
		out, err := NewDeviceBufferF32(make([]float32, len(data)))
		check(err)
		defer out.Release()
		r, err := NewRecorder()
		check(err)
		defer r.Free()
		if shared {
			setup(decodeRecorder{r})
		}
		for _, step := range [][2]*DeviceBuffer{{x, y}, {y, out}} {
			used, err := r.mappedGatedFFNAdd(step[0], gate, up, down, step[1], rows)
			check(err)
			if !used {
				t.Fatal("fused feed-forward declined")
			}
		}
		if jobs := r.share != nil && len(r.share.jobs) == 2; jobs != shared {
			t.Fatalf("shared=%v but CPU jobs=%v", shared, jobs)
		}
		check(r.Commit())
		check(r.Wait())
		result := make([]float32, len(data))
		check(out.DownloadF32(result))
		return result
	}
	for _, scale := range []float32{1, .5, 1} {
		want, got := run(false, rows, scale), run(true, rows, scale)
		var delta, reference float64
		for i, v := range want {
			d := float64(got[i] - v)
			delta += d * d
			reference += float64(v) * float64(v)
		}
		if rms := math.Sqrt(delta / reference); !(rms <= .003) || reference == 0 {
			t.Fatalf("scale %g: relative RMS error %g of %g", scale, rms, reference)
		}
	}

	// A recorder that is dropped before its submission leaves nothing waiting.
	x, err := NewDeviceBufferF32(activations)
	check(err)
	defer x.Release()
	r, err := NewRecorder()
	check(err)
	setup(decodeRecorder{r})
	if used, err := r.mappedGatedFFNAdd(x, gate, up, down, x, rows); err != nil || !used {
		t.Fatalf("used=%v, %v", used, err)
	}
	r.Free()
	if r.share != nil {
		t.Fatal("dropped recorder kept its CPU part")
	}
	// Committed work can also be freed without an explicit wait.
	check(r.Reset())
	if used, err := r.mappedGatedFFNAdd(x, gate, up, down, x, rows); err != nil || !used {
		t.Fatalf("used=%v, %v", used, err)
	}
	check(r.Commit())
	r.Free()
}

// Operands that overflow binary16 take the full-precision product.
func TestCPUPrefillJobFallsBack(t *testing.T) {
	const rows, n, k = 512, 128, 256
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(i%13) - 6
	}
	data, err := gguf.Quantize(w, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	x := tensor.New(tensor.F32, tensor.Shape{rows, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(1e6 + i)
	}
	out := make([]float32, rows*n)
	job := cpuFFNJob{x: x, weights: []gguf.QuantTensor{{Shape: []int{n, k}, GGType: qtQ4_K, Data: data}}, outputs: [][]float32{out}}
	if err := job.run(); err != nil {
		t.Fatal(err)
	}
	want, err := gguf.QMatMul(x, data, gguf.Q4_K, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range want.Storage().F32() {
		if out[i] != v {
			t.Fatalf("element %d is %g, want %g", i, out[i], v)
		}
	}
}
