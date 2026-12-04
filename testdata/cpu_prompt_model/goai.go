// The Go worker for the matched SmolLM2 float32 prompt-forward comparison.
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func loadModel(dir string) *nlp.Llama {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	check(err)
	cfg, err := nlp.LlamaConfigFromHF(data)
	check(err)
	weights, _, err := safetensors.LoadFile(filepath.Join(dir, "model.safetensors"))
	check(err)
	m, err := nlp.LlamaFromHF(weights, cfg)
	check(err)
	// The general Llama loader stores float64 parameters. Both timed paths
	// use float32 copies of the same original values.
	for _, p := range m.Params() {
		if p.Dtype() != tensor.F32 {
			*p = *p.Cast(tensor.F32)
		}
	}
	return m
}

func main() {
	if len(os.Args) != 6 {
		fmt.Fprintln(os.Stderr, "usage: worker model-dir inputs.json attention-backend samples output-dir")
		os.Exit(2)
	}
	model := loadModel(os.Args[1])
	runtime.GC()
	data, err := os.ReadFile(os.Args[2])
	check(err)
	var inputs [][]int
	check(json.Unmarshal(data, &inputs))
	name := backend.Name(os.Args[3])
	if name != backend.CPU && name != backend.BLAS {
		panic("expected cpu or blas")
	}
	samples, err := strconv.Atoi(os.Args[4])
	check(err)
	if samples < 1 {
		panic("expected positive sample count")
	}
	cpu, _ := backend.Get(backend.CPU)
	if _, ok := backend.Get(backend.BLAS); !ok {
		panic("BLAS backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu).WithOpBackend(backend.OpMatMul, backend.BLAS).WithOpBackend(backend.OpMHA, name)
	dir := os.Args[5]
	check(os.MkdirAll(dir, 0755))
	f, err := os.Create(filepath.Join(dir, "samples.csv"))
	check(err)
	_, err = fmt.Fprintln(f, "case,sample,ns")
	check(err)
	for i, ids := range inputs {
		for rep := 0; rep <= samples; rep++ {
			start := time.Now()
			logits, err := model.Forward(ctx, ids)
			check(err)
			ns := time.Since(start).Nanoseconds()
			if rep == 0 {
				if logits.Dtype() != tensor.F32 || !logits.Shape().Equal(tensor.Shape{len(ids), model.Config.Vocab}) {
					panic("unexpected logit tensor")
				}
				out, err := os.Create(filepath.Join(dir, fmt.Sprintf("case-%d.f32", i)))
				check(err)
				view := logits.Contiguous()
				check(binary.Write(out, binary.LittleEndian, view.Storage().F32()[view.Offset():][:view.Numel()]))
				check(out.Close())
			} else {
				_, err = fmt.Fprintf(f, "%d,%d,%d\n", i, rep, ns)
				check(err)
			}
			runtime.KeepAlive(logits)
		}
	}
	check(f.Close())
}
