//go:build darwin && cgo

package metal_test

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// IQ encoders are read-only. Store the fixture bytes in a GGUF payload,
// then view the three ranges as expert stacks backed by that mapping.
func mappedIQFixture(t *testing.T) (*gguf.RawFileHandle, [3]string) {
	t.Helper()
	const dim, hidden, experts = 256, 512, 3
	names := [3]string{"gate", "up", "down"}
	data := [][]byte{syntheticIQ1S(experts*hidden, dim, 11), syntheticIQ1S(experts*hidden, dim, 23), syntheticIQ3XXS(experts*dim, hidden, 31)}
	path := filepath.Join(t.TempDir(), "iq.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	size := len(data[0]) + len(data[1]) + len(data[2])
	if err := gguf.Write(f, &gguf.File{Tensors: map[string]*tensor.Tensor{"payload": tensor.New(tensor.F32, tensor.Shape{size / 4})}}); err != nil {
		t.Fatal(err)
	}
	if _, err = f.Seek(-int64(size), 2); err != nil {
		t.Fatal(err)
	}
	for _, part := range data {
		if _, err = f.Write(part); err != nil {
			t.Fatal(err)
		}
	}
	if _, err = f.Write(make([]byte, os.Getpagesize())); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	payload := raw.Tensors["payload"].Data
	for i, name := range names {
		qt, n, k := gguf.IQ1_S, hidden, dim
		if i == 2 {
			qt, n, k = gguf.IQ3_XXS, dim, hidden
		}
		part := payload[:len(data[i])]
		if !slices.Equal(part, data[i]) {
			t.Fatal("unexpected GGUF payload offset")
		}
		raw.Tensors[name] = gguf.QuantTensor{Shape: tensor.Shape{experts, n, k}, Data: part, GGType: uint32(qt)}
		payload = payload[len(part):]
	}
	return raw, names
}

func TestMappedIQExperts(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw, names := mappedIQFixture(t)
	dev := metal.Backend{}
	bad := names
	bad[2] = names[1]
	if _, err := dev.MapIQExperts(raw, bad); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("invalid down: %v", err)
	}
	bank, err := dev.MapIQExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	const dim, hidden = 256, 512
	x := make([]float32, dim*3)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*.07) * 0.07)
	}
	routes := [][]backend.ExpertToken{{{Row: 0, Weight: 0.4}, {Row: 2, Weight: 1}}, nil, {{Row: 0, Weight: 0.6}, {Row: 1, Weight: 1}}}
	if err = bank.Add(make([]float32, len(x)), x, [][]backend.ExpertToken{{{Row: 3}}, nil, nil}, 1); err == nil {
		t.Fatal("accepted out-of-bounds route")
	}
	// Independent reference uses the GGUF decoder and host arithmetic.
	mul := func(name string, e int, in []float32) []float32 {
		w := raw.Tensors[name]
		n, k := w.Shape[1], w.Shape[2]
		stride := len(w.Data) / 3
		y, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, in), w.Data[e*stride:][:stride], gguf.QuantType(w.GGType), n, k)
		if err != nil {
			t.Fatal(err)
		}
		return y.Storage().F32()
	}
	for _, limit := range []float32{0.12, 0} {
		want := slices.Clone(x)
		for e, rs := range routes {
			for _, r := range rs {
				in := x[r.Row*dim:][:dim]
				g, u := mul("gate", e, in), mul("up", e, in)
				for j := range hidden {
					if limit > 0 {
						g[j] = min(g[j], limit)
						u[j] = min(max(u[j], -limit), limit)
					}
					g[j] = g[j] / (1 + float32(math.Exp(float64(-g[j])))) * u[j]
				}
				for j, v := range mul("down", e, g) {
					want[r.Row*dim+j] += v * r.Weight
				}
			}
		}
		runtime.GC()
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				got := slices.Clone(x)
				if err := bank.Add(got, x, routes, limit); err != nil {
					t.Error(err)
					return
				}
				for i, v := range got {
					if !(math.Abs(float64(v-want[i])) <= 1e-4*(1+math.Abs(float64(want[i])))) {
						t.Errorf("limit %g output %d = %g, want %g", limit, i, v, want[i])
						return
					}
				}
			})
		}
		wg.Wait()
	}
	if err := bank.Close(); err != nil {
		t.Fatal(err)
	}
	if err := bank.Add(slices.Clone(x), x, routes, 1); err == nil {
		t.Fatal("accepted closed bank")
	}
}
