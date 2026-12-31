package nn

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkNF4Training includes each decode and optionally chains two
// distinct layers through one scratch buffer before reversing both.
func BenchmarkNF4Training(b *testing.B) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, s := range [][3]int{{16, 1024, 8}, {64, 512, 16}} {
			m, d, r := s[0], s[1], s[2]
			matrix := func(h, w, seed int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{h, w})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i*seed%127-63) / 2048
				}
				return x
			}
			x := matrix(m, d, 1)
			var layers [2]*QLoRALinear
			var ws [2]*QLoRAWorkspace
			var scratch QLoRAScratch
			for i := range layers {
				q, err := NewQLoRA(matrix(d, d, 1+i), 64, r, float64(2*r), 42)
				if err != nil {
					b.Fatal(err)
				}
				q.A, q.B = matrix(d, r, 3+i), matrix(r, d, 5+i)
				layers[i] = q
				ws[i], err = NewQLoRAWorkspace(be, q, m, &scratch)
				if err != nil {
					b.Fatal(err)
				}
				if dir := os.Getenv("GOAI_BENCH_NF4_EXPORT"); dir != "" {
					path := filepath.Join(dir, fmt.Sprintf("d%d-l%d.nf4", d, i))
					f, err := os.Create(path)
					if err != nil {
						b.Fatal(err)
					}
					for _, v := range []any{nf4Codes, q.packed, q.absmax} {
						if err = binary.Write(f, binary.LittleEndian, v); err != nil {
							f.Close()
							b.Fatal(err)
						}
					}
					if err = f.Close(); err != nil {
						b.Fatal(err)
					}
				}
			}
			for _, mode := range []string{"adapter", "input", "stack"} {
				count := 1
				if mode == "stack" {
					count = 2
				}
				needX := mode != "adapter"
				params := layers[0].Params()
				if count == 2 {
					params = append(params, layers[1].Params()...)
				}
				if needX {
					params = append(params, x)
				}
				for _, impl := range []string{"tape", "reuse"} {
					b.Run(fmt.Sprintf("%v/%s/m%d-d%d-r%d-%s", name, impl, m, d, r, mode), func(b *testing.B) {
						step := func() {
							y := x
							var err error
							if impl == "tape" {
								tape := autograd.NewTapeOn(be)
								for _, q := range layers[:count] {
									y, err = q.Forward(tape.Context(), y)
									if err != nil {
										b.Fatal(err)
									}
								}
								if err = tape.BackwardOnce(y, params); err != nil {
									b.Fatal(err)
								}
								return
							}
							for _, w := range ws[:count] {
								y, err = w.Forward(y)
								if err != nil {
									b.Fatal(err)
								}
							}
							var dy *tensor.Tensor
							for i := count - 1; i >= 0; i-- {
								_, _, dy, err = ws[i].Backward(dy, needX)
								if err != nil {
									b.Fatal(err)
								}
							}
						}
						step()
						b.ReportAllocs()
						for b.Loop() {
							step()
						}
					})
				}
			}
		}
	}
}
