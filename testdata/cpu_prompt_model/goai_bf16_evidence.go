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
	"runtime/pprof"
	"strconv"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func parameterDigest(model *nlp.QuantLlama) string {
	h := sha256.New()
	var buf [4096]byte
	write := func(t *tensor.Tensor) {
		check(binary.Write(h, binary.LittleEndian, uint32(t.Ndim())))
		for _, n := range t.Shape() {
			check(binary.Write(h, binary.LittleEndian, uint64(n)))
		}
		values := t.Contiguous().Storage().F32()[:t.Numel()]
		for len(values) > 0 {
			n := min(len(values), len(buf)/4)
			for i, x := range values[:n] {
				binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(x))
			}
			h.Write(buf[:4*n])
			values = values[n:]
		}
	}
	projection := func(w *nn.QuantLinear) {
		f, err := gguf.Dequantize(w.Weight, w.QT, w.In*w.Out)
		check(err)
		matrix, err := f.Reshape(tensor.Shape{w.Out, w.In})
		check(err)
		view, err := matrix.Transpose(0, 1)
		check(err)
		write(view)
	}
	write(model.TokEmb)
	for _, block := range model.Blocks {
		write(block.AttnNorm.Gamma)
		for _, w := range []*nn.QuantLinear{block.Wq, block.Wk, block.Wv, block.Wo} {
			projection(w)
		}
		write(block.FFNNorm.Gamma)
		for _, b := range []*tensor.Tensor{block.Bq, block.Bk, block.Bv} {
			if b != nil {
				write(b)
			}
		}
		for _, n := range []*nn.RMSNorm{block.QNorm, block.KNorm} {
			if n != nil {
				write(n.Gamma)
			}
		}
		for _, w := range []*nn.QuantLinear{block.FFN.Gate, block.FFN.Up, block.FFN.Down} {
			projection(w)
		}
	}
	write(model.Norm.Gamma)
	projection(model.Out)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func loadBF16HF(dir string) (*nlp.QuantLlama, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := nlp.LlamaConfigFromHF(data)
	if err != nil {
		return nil, err
	}
	weights, _, err := safetensors.LoadFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	dense, err := nlp.LlamaFromHFWithOptions(weights, cfg, nlp.LlamaHFOptions{Dtype: tensor.F32, KeepProjectionLayout: true})
	if err != nil {
		return nil, err
	}
	return nlp.QuantizeLlama(dense, gguf.BF16)
}

func main() {
	if len(os.Args) != 6 && len(os.Args) != 7 {
		fmt.Fprintln(os.Stderr, "usage: worker model-dir inputs.json attention-backend samples output-dir [layout]")
		os.Exit(2)
	}
	var before, after, live runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	prepareStart := time.Now()
	model, err := loadBF16HF(os.Args[1])
	check(err)
	defer func() { check(model.Close()) }()
	prepare := time.Since(prepareStart)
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
	if os.Getenv("GOAI_BENCH_PROFILE_DECODE") == "1" {
		for _, ids := range inputs {
			_, err := model.Forward(ctx, ids)
			check(err)
		}
		capture, err := os.Create(filepath.Join(dir, "cpu.pprof"))
		check(err)
		runtime.SetBlockProfileRate(1)
		check(pprof.StartCPUProfile(capture))
		start := time.Now()
		for i := range samples {
			_, err := model.Forward(ctx, inputs[i%len(inputs)])
			check(err)
		}
		elapsed := time.Since(start)
		pprof.StopCPUProfile()
		check(capture.Close())
		runtime.SetBlockProfileRate(0)
		blocked, err := os.Create(filepath.Join(dir, "block.pprof"))
		check(err)
		check(pprof.Lookup("block").WriteTo(blocked, 0))
		check(blocked.Close())
		fmt.Printf("workers=%d samples=%d mean=%s\n", runtime.GOMAXPROCS(0), samples, elapsed/time.Duration(samples))
		return
	}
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
				if i == 0 {
					if path := os.Getenv("GOAI_BENCH_BF16_AUDIT"); path != "" {
						var residency runtime.MemStats
						runtime.GC()
						runtime.ReadMemStats(&residency)
						audit, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
						check(err)
						_, err = fmt.Fprintf(audit, "%d,%d,%d,%d\n", len(ids), ns, residency.HeapAlloc, live.HeapAlloc)
						check(err)
						check(audit.Close())
					}
				}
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
