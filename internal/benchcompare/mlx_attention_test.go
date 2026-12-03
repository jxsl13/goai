//go:build darwin && cgo

package benchcompare

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
)

// TestMLXAttentionFixture runs the Go side of testdata/bench_mlx_attention.py.
// Inputs are token-major float32 arrays. Timings include command recording,
// submission and completion. The output is downloaded once for comparison.
func TestMLXAttentionFixture(t *testing.T) {
	dir := os.Getenv("GOAI_MLX_ATTENTION_DIR")
	if dir == "" {
		t.Skip("run testdata/bench_mlx_attention.py to supply the comparison fixtures")
	}
	outDir := os.Getenv("GOAI_MLX_ATTENTION_OUT")
	if outDir == "" {
		t.Fatal("set GOAI_MLX_ATTENTION_OUT to the worker output directory")
	}
	arm := os.Getenv("GOAI_MLX_ATTENTION_ARM")
	if arm != "goai-default" && arm != "goai-flashmm" {
		t.Fatalf("unknown GoAI attention arm %q", arm)
	}
	if !metal.Available() {
		t.Fatal("the comparison requires Metal")
	}
	files, err := filepath.Glob(filepath.Join(dir, "fixture-*.npz"))
	if err != nil || len(files) == 0 {
		t.Fatalf("attention fixtures in %q: count %d, error %v", dir, len(files), err)
	}
	for _, file := range files {
		name := strings.TrimSuffix(filepath.Base(file), ".npz")
		t.Run(name, func(t *testing.T) {
			arrays, err := npz.LoadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			q, k, v := arrays["q"], arrays["k"], arrays["v"]
			if q == nil || k == nil || v == nil || q.Ndim() != 3 || k.Ndim() != 3 || !k.Shape().Equal(v.Shape()) ||
				q.Dtype() != tensor.F32 || k.Dtype() != tensor.F32 || v.Dtype() != tensor.F32 {
				t.Fatal("expected rank-three float32 Q, K and V with matching K/V shapes")
			}
			sq, heads, dk := q.Shape()[0], q.Shape()[1], q.Shape()[2]
			sk, kvHeads := k.Shape()[0], k.Shape()[1]
			if sq < 1 || sk < sq || heads < 1 || kvHeads < 1 || heads%kvHeads != 0 || dk != 64 || k.Shape()[2] != dk {
				t.Fatalf("unsupported attention shapes %v, %v", q.Shape(), k.Shape())
			}
			buffer := func(a *tensor.Tensor) *metal.DeviceBuffer {
				t.Helper()
				b, err := metal.NewDeviceBufferF32(a.Contiguous().Storage().F32())
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			result := tensor.New(tensor.F32, q.Shape())
			qb, kb, vb, out := buffer(q), buffer(k), buffer(v), buffer(result)
			forward := func() {
				t.Helper()
				rec, err := metal.NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				if arm == "goai-flashmm" {
					err = rec.FlashMM(qb, kb, vb, out, sq, sk, heads*dk, heads, kvHeads, 1, 0.125)
				} else {
					err = rec.MHA(qb, kb, vb, out, sq, sk, heads*dk, heads, kvHeads, dk, 1, 0, 0.125)
				}
				if err == nil {
					err = rec.Finish()
				}
				rec.Free()
				if err != nil {
					t.Fatal(err)
				}
			}
			warm := time.Now()
			for i := 0; i < 3 || time.Since(warm) < 200*time.Millisecond; i++ {
				forward()
			}
			var ns [9]int64
			for i := range ns {
				start := time.Now()
				for range 8 {
					forward()
				}
				ns[i] = time.Since(start).Nanoseconds() / 8
			}
			if err := out.DownloadF32(result.Storage().F32()); err != nil {
				t.Fatal(err)
			}
			dest := filepath.Join(outDir, name)
			if err := npz.SaveFile(dest+".npz", map[string]*tensor.Tensor{"out": result}); err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(struct {
				Device  string   `json:"device"`
				Version string   `json:"version"`
				Samples [9]int64 `json:"samples_ns"`
			}{metal.DeviceName(), runtime.Version(), ns})
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(dest+".json", data, 0600); err != nil {
				t.Fatal(err)
			}
		})
	}
}
