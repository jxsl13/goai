// The Go worker for the matched SmolLM2 float32 prompt-forward comparison.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	_ "github.com/jxsl13/goai/backend/cpu"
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

func loadModel(dir, layout string) (*nlp.Llama, time.Duration) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	check(err)
	cfg, err := nlp.LlamaConfigFromHF(data)
	check(err)
	weights, _, err := safetensors.LoadFile(filepath.Join(dir, "model.safetensors"))
	check(err)
	start := time.Now()
	if layout != "legacy" {
		if layout != "dense" && layout != "checkpoint" {
			panic("expected legacy, dense or checkpoint layout")
		}
		model, err := nlp.LlamaFromHFWithOptions(weights, cfg, nlp.LlamaHFOptions{Dtype: tensor.F32, KeepProjectionLayout: layout == "checkpoint"})
		check(err)
		return model, time.Since(start)
	}
	m, err := nlp.LlamaFromHF(weights, cfg)
	check(err)
	// The general Llama loader stores float64 parameters. Both timed paths
	// use float32 copies of the same original values.
	for _, p := range m.Params() {
		if p.Dtype() != tensor.F32 {
			*p = *p.Cast(tensor.F32)
		}
	}
	return m, time.Since(start)
}

// Hash the logical float32 values, independently of physical storage order.
// This runs outside both the load measurements and the forward timings.
func parameterDigest(model *nlp.Llama) string {
	h := sha256.New()
	var bits [4096]byte
	for _, p := range model.Params() {
		check(binary.Write(h, binary.LittleEndian, uint32(p.Ndim())))
		for _, n := range p.Shape() {
			check(binary.Write(h, binary.LittleEndian, uint64(n)))
		}
		values := p.Contiguous().Storage().F32()[:p.Numel()]
		for len(values) > 0 {
			n := min(len(values), len(bits)/4)
			for i, x := range values[:n] {
				binary.LittleEndian.PutUint32(bits[4*i:], math.Float32bits(x))
			}
			h.Write(bits[:4*n])
			values = values[n:]
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

func main() {
	if len(os.Args) != 6 && len(os.Args) != 7 {
		fmt.Fprintln(os.Stderr, "usage: worker model-dir inputs.json attention-backend samples output-dir [layout]")
		os.Exit(2)
	}
	layout := "legacy"
	if len(os.Args) == 7 {
		layout = os.Args[6]
	}
	var before, after, live runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	model, prepare := loadModel(os.Args[1], layout)
	load := time.Since(start)
	runtime.ReadMemStats(&after)
	runtime.GC()
	runtime.ReadMemStats(&live)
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
	matmul := backend.BLAS
	if v := os.Getenv("GOAI_BENCH_MATMUL"); v != "" {
		matmul = backend.Name(v)
	}
	if matmul != backend.BLAS && matmul != backend.CPU {
		panic("expected cpu or blas matrix products")
	}
	if _, ok := backend.Get(backend.BLAS); !ok && (name == backend.BLAS || matmul == backend.BLAS) {
		panic("BLAS backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu).WithOpBackend(backend.OpMatMul, matmul).WithOpBackend(backend.OpMHA, name)
	dir := os.Args[5]
	check(os.MkdirAll(dir, 0755))
	if len(os.Args) == 7 {
		stats, err := os.Create(filepath.Join(dir, "load.csv"))
		check(err)
		_, err = fmt.Fprintln(stats, "load_ns,prepare_ns,go_allocated_bytes,go_live_bytes,parameter_sha256")
		check(err)
		_, err = fmt.Fprintf(stats, "%d,%d,%d,%d,%s\n", load.Nanoseconds(), prepare.Nanoseconds(), after.TotalAlloc-before.TotalAlloc, live.HeapAlloc, parameterDigest(model))
		check(err)
		check(stats.Close())
		runtime.GC()
	}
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
