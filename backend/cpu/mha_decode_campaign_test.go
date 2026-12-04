package cpu_test

import (
	"encoding/binary"
	"encoding/csv"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkGroupedQueryDecode is the Go worker for the matched CPU attention
// campaign. Each invocation returns a fresh output through public dispatch.
func BenchmarkGroupedQueryDecode(b *testing.B) {
	path := os.Getenv("GOAI_GROUPED_DECODE_SHAPES")
	if path == "" {
		b.Skip("set GOAI_GROUPED_DECODE_SHAPES to run the matched benchmark")
	}
	f, err := os.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	shapes, err := csv.NewReader(f).ReadAll()
	f.Close()
	if err != nil {
		b.Fatal(err)
	}
	name := backend.Name(os.Getenv("GOAI_GROUPED_DECODE_BACKEND"))
	if name == "" {
		name = backend.CPU
	}
	provider, ok := backend.Get(name)
	if !ok {
		b.Fatalf("backend %q unavailable", name)
	}
	ctx := backend.NewContext().WithBackend(provider)
	input := func(rows, cols int, seed uint32) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range x.Storage().F32() {
			v := (uint32(i) + seed) * 2654435761
			v = (v ^ (v >> 16)) * 2246822519
			x.Storage().F32()[i] = float32(int((v>>17)&255)-127) / 128
		}
		return x
	}
	for _, s := range shapes[1:] {
		b.Run(s[0], func(b *testing.B) {
			var dims [6]int
			for i := range dims {
				dims[i], err = strconv.Atoi(s[i+1])
				if err != nil || dims[i] < 0 {
					b.Fatalf("invalid shape %v", s)
				}
			}
			q, k, h, kv, dim, window := dims[0], dims[1], dims[2], dims[3], dims[4], dims[5]
			ins := []*tensor.Tensor{input(q, h*dim, 13), input(k, kv*dim, 14), input(k, kv*dim, 15)}
			attr := backend.AttnAttrs{Heads: h, KVHeads: kv, Window: window}
			if len(s) > 7 {
				switch s[7] {
				case "1":
					attr.Causal = true
				case "0":
				default:
					b.Fatalf("invalid causal flag %q", s[7])
				}
			}
			var result []*tensor.Tensor
			b.ReportAllocs()
			for b.Loop() {
				var e error
				result, e = backend.Execute(ctx, backend.OpMHA, ins, attr)
				if e != nil {
					b.Fatal(e)
				}
			}
			if dir := os.Getenv("GOAI_GROUPED_DECODE_OUTPUT"); dir != "" {
				out, e := os.Create(filepath.Join(dir, s[0]+".f32"))
				if e != nil {
					b.Fatal(e)
				}
				e = binary.Write(out, binary.LittleEndian, result[0].Storage().F32()[:result[0].Numel()])
				closeErr := out.Close()
				if e != nil {
					b.Fatal(e)
				}
				if closeErr != nil {
					b.Fatal(closeErr)
				}
			}
		})
	}
}
