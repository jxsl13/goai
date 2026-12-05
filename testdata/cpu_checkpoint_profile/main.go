// The Go worker for the matched SmolLM2 float32 prompt-forward comparison.
package main

import (
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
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

func main() {
	model, _ := loadModel(os.Args[1], "checkpoint")
	device, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(device).WithOpBackend(backend.OpMatMul, backend.CPU).WithOpBackend(backend.OpMHA, backend.CPU)
	input := make([]int, 512)
	for i := range input {
		input[i] = (71*i + 17) % model.Config.Vocab
	}
	runtime.GC()
	for range 2 {
		_, err := model.Forward(ctx, input)
		check(err)
	}
	out, err := os.Create(os.Args[2])
	check(err)
	check(pprof.StartCPUProfile(out))
	for range 12 {
		logits, err := model.Forward(ctx, input)
		check(err)
		runtime.KeepAlive(logits)
	}
	pprof.StopCPUProfile()
	check(out.Close())
}
