//go:build darwin && cgo

package metal_test

import (
	"errors"
	"fmt"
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

func TestMappedIQExpertsWithShared(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw, names := mappedIQFixture(t)
	bank, err := (metal.Backend{}).MapIQExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	concurrent := bank.(interface {
		AddWithShared([]float32, [][]backend.ExpertToken, float32, func() ([]float32, error)) ([]float32, error)
	})
	const dim = 256
	x := make([]float32, dim*8)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*.041) * .03)
	}
	routes := make([][]backend.ExpertToken, 3)
	for e := range routes {
		for i := range 8 {
			routes[e] = append(routes[e], backend.ExpertToken{Row: i, Weight: float32(e+1) / 6})
		}
	}
	want := slices.Clone(x)
	if err := bank.Add(want, x, routes, .12); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			got, err := concurrent.AddWithShared(x, routes, .12, func() ([]float32, error) { return slices.Clone(x), nil })
			if err != nil || !slices.Equal(got, want) {
				t.Errorf("overlap changed the serial result: %v", err)
			}
		})
	}
	wg.Wait()
	fault := errors.New("shared projection failed")
	for _, bad := range [][][]backend.ExpertToken{routes, nil} {
		got, err := concurrent.AddWithShared(x, bad, .12, func() ([]float32, error) { return nil, fault })
		if got != nil || !errors.Is(err, fault) {
			t.Fatalf("shared failure: got %d values, %v", len(got), err)
		}
	}
	dst := slices.Clone(x)
	if _, err := concurrent.AddWithShared(x, nil, .12, func() ([]float32, error) { return dst, nil }); err == nil || !slices.Equal(x, dst) {
		t.Fatal("failed device projection modified the shared result")
	}
	if _, err := concurrent.AddWithShared(x, routes, .12, func() ([]float32, error) { return dst[:dim], nil }); err == nil {
		t.Fatal("accepted a short shared result")
	}
}

// Compare grouped projections to indexed ones on the same banks. Each
// expert sees a different number of rows and output slots can overlap.
func TestMappedIQExpertTiles(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw, names := mappedIQFixture(t)
	bank, err := (metal.Backend{}).MapIQExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	width := bank.(interface{ ExpertPromptRows() int }).ExpertPromptRows()
	if metal.DeviceName() != "Apple M2 Pro" {
		if width != 0 {
			t.Fatalf("unexpected tile width %d", width)
		}
		return
	}
	if width != 256 {
		t.Fatalf("prompt rows = %d", width)
	}
	const dim, rows = 256, 103
	input := make([]float32, rows*dim)
	for i := range input {
		input[i] = float32(math.Sin(.029*float64(i)) * .033)
	}
	routes := make([][]backend.ExpertToken, 3)
	for i := range rows {
		routes[0] = append(routes[0], backend.ExpertToken{Row: i, Weight: .3})
		if i%2 == 0 {
			routes[1] = append(routes[1], backend.ExpertToken{Row: i, Weight: .7})
		}
		if i == 4 {
			routes[2] = append(routes[2], backend.ExpertToken{Row: i, Weight: .6})
		}
	}
	for _, limit := range []float32{0, .05} {
		got, want := slices.Clone(input), slices.Clone(input)
		if err := bank.Add(got, input, routes, limit); err != nil {
			t.Fatal(err)
		}
		for start := 0; start < rows; start += 32 {
			end := min(start+32, rows)
			chunk := make([][]backend.ExpertToken, 3)
			for expert, group := range routes {
				for _, r := range group {
					if r.Row >= start && r.Row < end {
						r.Row -= start
						chunk[expert] = append(chunk[expert], r)
					}
				}
			}
			if err := bank.Add(want[start*dim:end*dim], input[start*dim:end*dim], chunk, limit); err != nil {
				t.Fatal(err)
			}
		}
		for i, v := range got {
			if !(math.Abs(float64(v-want[i])) <= 1e-4*(1+math.Abs(float64(want[i])))) {
				t.Fatalf("limit %g value %d got %g want %g", limit, i, v, want[i])
			}
		}
	}
}

// Use trained weights with fixed routes to isolate indexed projection
// and accumulation from router and attention changes.
func BenchmarkIndexedIQExperts(b *testing.B) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_V4_GGUF")
	if path == "" || !metal.Available() {
		b.Skip("requires Metal and GOAI_BENCH_DEEPSEEK_V4_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	names := [3]string{"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}
	bank, err := (metal.Backend{}).MapIQExperts(raw, names)
	if err != nil {
		b.Fatal(err)
	}
	defer bank.Close()
	shape := raw.Tensors[names[0]].Shape
	experts, dim := shape[0], shape[2]
	k, _ := raw.Metadata["deepseek4.expert_used_count"].(uint32)
	if k == 0 || int(k) > experts {
		b.Fatal("invalid expert count")
	}
	for _, rows := range []int{1, 8, 16, 32, 64} {
		b.Run(fmt.Sprintf("rows=%d", rows), func(b *testing.B) {
			x := make([]float32, rows*dim)
			for i := range x {
				x[i] = float32(i%31) / 31
			}
			routes := make([][]backend.ExpertToken, experts)
			for row := range rows {
				for j := range int(k) {
					e := (row*37 + j) % experts
					routes[e] = append(routes[e], backend.ExpertToken{Row: row, Weight: 1 / float32(k)})
				}
			}
			dst := make([]float32, len(x))
			for b.Loop() {
				clear(dst)
				if err := bank.Add(dst, x, routes, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
