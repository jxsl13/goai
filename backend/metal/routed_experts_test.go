//go:build darwin && cgo

package metal

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestRoutedQ4KSwiGLU(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const tokens, dim, hidden = 75, 256, 512
	// Expert zero handles every token. Route the second choice in a
	// noncontiguous order. Exercise a full eight-row tile, then leave
	// one valid row in the second, third and fourth SIMD groups.
	var second [tokens]int
	row := 0
	for i, count := range [...]int{8, 9, 17, 25, 16} {
		for range count {
			second[row] = i + 1
			row = (row + 13) % tokens
		}
	}
	// The transpose forces a strided source.
	base := tensor.New(tensor.F32, tensor.Shape{dim, tokens})
	for i := range base.Storage().F32() {
		base.Storage().F32()[i] = float32(math.Sin(float64(i*7+1)) * .25)
	}
	x, err := base.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	experts := make([]backend.Q4KExpert, 6)
	makeWeight := func(n, k, seed int) ([]byte, []float32) {
		v := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range v.Storage().F32() {
			v.Storage().F32()[i] = float32(math.Sin(float64(i*seed+11)) * .06)
		}
		data, err := gguf.Quantize(v, gguf.Q4_K)
		if err != nil {
			t.Fatal(err)
		}
		w, err := (gguf.QuantTensor{GGType: uint32(gguf.Q4_K), Shape: v.Shape(), Data: data}).Dequantize()
		if err != nil {
			t.Fatal(err)
		}
		return data, w.Storage().F32()
	}
	dot := func(a, b []float32) float32 {
		var sum float64
		for i, x := range a {
			sum += float64(x) * float64(b[i])
		}
		return float32(sum)
	}
	input := x.Contiguous().Storage().F32()
	want := make([]float32, tokens*dim)
	for i := range experts {
		gb, g := makeWeight(hidden, dim, 3+2*i)
		ub, u := makeWeight(hidden, dim, 5+2*i)
		db, d := makeWeight(dim, hidden, 7+2*i)
		experts[i] = backend.Q4KExpert{Gate: gb, Up: ub, Down: db}
		for row := range tokens {
			weight := float32(.75)
			if i != 0 {
				if i != second[row] {
					continue
				}
				weight = .25
			}
			experts[i].Tokens = append(experts[i].Tokens, backend.ExpertToken{Row: row, Weight: weight})
			v := input[row*dim : (row+1)*dim]
			act := make([]float32, hidden)
			for j := range act {
				a := dot(v, g[j*dim:(j+1)*dim])
				b := dot(v, u[j*dim:(j+1)*dim])
				act[j] = a / (1 + float32(math.Exp(float64(-a)))) * b
			}
			for j := range dim {
				want[row*dim+j] += weight * dot(act, d[j*hidden:(j+1)*hidden])
			}
		}
	}
	experts = append([]backend.Q4KExpert{{}}, experts...) // an idle expert needs no uploaded weights
	got, used, err := (Backend{}).RoutedQ4KSwiGLU(x, experts, hidden, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !used {
		t.Skip("matrix-unit pipeline unavailable")
	}
	for i, v := range got.Storage().F32() {
		if !(math.Abs(float64(v-want[i])) <= 5e-5*math.Max(1, math.Abs(float64(want[i])))) {
			t.Fatalf("output %d = %g, want %g", i, v, want[i])
		}
	}
	t.Run("dense view with offset", func(t *testing.T) {
		storage := tensor.New(tensor.F32, tensor.Shape{tokens + 2, dim})
		copy(storage.Storage().F32()[dim:], input)
		view, err := storage.Slice(0, 1, tokens+1)
		if err != nil {
			t.Fatal(err)
		}
		y, used, err := (Backend{}).RoutedQ4KSwiGLU(view, experts, hidden, 2)
		if !used || err != nil {
			t.Fatalf("offset input: used=%t err=%v", used, err)
		}
		if !slices.Equal(y.Storage().F32(), got.Storage().F32()) {
			t.Fatal("dense offset and strided inputs produced different expert outputs")
		}
		if !slices.Equal(storage.Storage().F32()[dim:][:len(input)], input) {
			t.Fatal("expert reduction modified the caller's activation rows")
		}
	})
	t.Run("concurrent scratch", func(t *testing.T) {
		zero := tensor.New(tensor.F32, x.Shape())
		var wg sync.WaitGroup
		start := make(chan struct{})
		for worker := range 4 {
			wg.Go(func() {
				<-start
				input := x
				if worker%2 == 1 {
					input = zero
				}
				for range 3 {
					y, used, err := (Backend{}).RoutedQ4KSwiGLU(input, experts, hidden, 2)
					if !used || err != nil {
						t.Errorf("used=%t, err=%v", used, err)
						return
					}
					for j, v := range y.Storage().F32() {
						target := float32(0)
						if worker%2 == 0 {
							target = got.Storage().F32()[j]
						}
						if v != target {
							t.Errorf("worker %d output %d = %g, want %g", worker, j, v, target)
							return
						}
					}
				}
			})
		}
		close(start)
		wg.Wait()
	})
	experts[1].Tokens[1].Row = 0
	if _, _, err := (Backend{}).RoutedQ4KSwiGLU(x, experts, hidden, 2); err == nil {
		t.Fatal("accepted duplicate expert assignment")
	}
}

// Compare both bindings of the same kernel, including an unused expert between
// active experts. Its original index must survive grouping in the mapped banks.
func TestMappedRoutedQ4KSwiGLU(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const n, dim, hidden, e = 65, 256, 512, 3
	names := [3]string{"gate", "up", "down"}
	f := &gguf.File{Tensors: make(map[string]*tensor.Tensor)}
	types := make(map[string]gguf.QuantType)
	for i, name := range names {
		rows, cols := hidden, dim
		if i == 2 {
			rows, cols = cols, rows
		}
		w := tensor.New(tensor.F32, tensor.Shape{e, rows, cols})
		for j := range w.Storage().F32() {
			w.Storage().F32()[j] = float32(math.Sin(float64(j*(2*i+1)+7)) * .03)
		}
		f.Tensors[name] = w
		types[name] = gguf.Q4_K
	}
	path := filepath.Join(t.TempDir(), "experts.gguf")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	err = gguf.WriteQuantized(file, f, types)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = file.Write(make([]byte, os.Getpagesize())); err != nil {
		t.Fatal(err)
	}
	if err = file.Close(); err != nil {
		t.Fatal(err)
	}
	model, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	x := tensor.New(tensor.F32, tensor.Shape{n, dim})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Cos(float64(i)))
	}
	routes := make([][]backend.ExpertToken, e)
	for i := range n {
		index := 2 * (i % 2)
		routes[index] = append(routes[index], backend.ExpertToken{Row: i, Weight: 1})
	}
	result, used, err := (Backend{}).RoutedMappedQ4KSwiGLU(x, model, names, routes, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !used {
		if runtime.GOARCH == "arm64" {
			t.Fatal("mapped expert dispatch declined on Apple Silicon")
		}
		t.Skip("mapped Metal pipeline unavailable")
	}
	experts := make([]backend.Q4KExpert, e)
	for i := range experts {
		part := func(name string) []byte {
			w := model.Tensors[name].Data
			stride := len(w) / e
			return w[i*stride : (i+1)*stride]
		}
		experts[i] = backend.Q4KExpert{Gate: part("gate"), Up: part("up"), Down: part("down"), Tokens: routes[i]}
	}
	want, used, err := (Backend{}).RoutedQ4KSwiGLU(x, experts, hidden, 1)
	if err != nil || !used {
		t.Fatalf("copied: used=%v err=%v", used, err)
	}
	if !slices.Equal(result.Storage().F32(), want.Storage().F32()) {
		t.Fatal("mapped and copied outputs differ")
	}
	if DeviceName() == "Apple M2 Pro" {
		for _, size := range []int{32, 33, 63} {
			prefix, err := x.Slice(0, 0, size)
			if err != nil {
				t.Fatal(err)
			}
			shortRoutes := make([][]backend.ExpertToken, e)
			for i := range size {
				id := 2 * (i % 2)
				shortRoutes[id] = append(shortRoutes[id], backend.ExpertToken{Row: i, Weight: 1})
			}
			short, used, err := (Backend{}).RoutedMappedQ4KSwiGLU(prefix, model, names, shortRoutes, 1)
			if err != nil || !used {
				t.Fatalf("%d mapped rows: used=%v err=%v", size, used, err)
			}
			if !slices.Equal(short.Storage().F32(), want.Storage().F32()[:size*dim]) {
				t.Fatalf("%d mapped rows differ from the copied-weight reference", size)
			}
		}
	}
	if err := model.Close(); err != nil {
		t.Fatal(err)
	}
	if _, used, _ := (Backend{}).RoutedMappedQ4KSwiGLU(x, model, names, routes, 1); used {
		t.Fatal("used closed mapping")
	}
}
