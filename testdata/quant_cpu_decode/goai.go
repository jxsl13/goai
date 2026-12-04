package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/blas"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/testdata/quant_cpu_decode/internal/cputime"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	if len(os.Args) != 5 && len(os.Args) != 6 {
		fmt.Fprintln(os.Stderr, "usage: goai-worker model.gguf tokens.txt output-dir samples [parallel-streams|attention]")
		os.Exit(2)
	}
	path, tokens, out := os.Args[1], os.Args[2], os.Args[3]
	samples, err := strconv.Atoi(os.Args[4])
	check(err)
	if samples < 1 {
		panic("samples must be positive")
	}
	check(os.MkdirAll(out, 0755))
	name := backend.Name(os.Getenv("GOAI_QUANT_CPU_BACKEND"))
	if name == "" {
		name = backend.CPU
	}
	cpu, ok := backend.Get(name)
	if !ok {
		panic(fmt.Sprintf("CPU backend %q unavailable", name))
	}
	backend.SetPreference(name, backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	if name := backend.Name(os.Getenv("GOAI_QUANT_CPU_ATTENTION")); name != "" {
		p, ok := backend.Get(name)
		if !ok {
			panic(fmt.Sprintf("attention backend %q unavailable", name))
		}
		if _, ok := p.Kernel(backend.OpMHA, tensor.F32); !ok {
			panic(fmt.Sprintf("attention backend %q does not provide float32 MHA", name))
		}
		if name != cpu.Name() {
			ctx = ctx.WithOpBackend(backend.OpMHA, name)
		}
	}
	f, err := os.Open(path)
	check(err)
	raw, err := gguf.ReadRaw(f)
	check(err)
	check(f.Close())
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	check(err)
	defer model.Close()
	f, err = os.Open(tokens)
	check(err)
	var ids []int
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		id, err := strconv.Atoi(scanner.Text())
		check(err)
		ids = append(ids, id)
	}
	check(scanner.Err())
	check(f.Close())
	if len(ids) != 32 {
		panic("expected 32 tokens")
	}
	if len(os.Args) == 6 {
		if os.Args[5] == "attention" {
			longAttention(model, ctx, ids, out, samples)
			return
		}
		streams, err := strconv.Atoi(os.Args[5])
		check(err)
		if streams < 1 {
			panic("parallel-streams must be positive")
		}
		concurrent(model, ctx, ids, out, samples, streams)
		return
	}
	cache := model.NewCache()
	step := func(pos int) *tensor.Tensor {
		y, err := model.DecodeStep(ctx, cache, ids[pos], pos)
		check(err)
		return y
	}
	f, err = os.Create(filepath.Join(out, "logits.f32"))
	check(err)
	for i := range 32 {
		y := step(i)
		check(binary.Write(f, binary.LittleEndian, y.Storage().F32()[y.Offset():][:model.Config.Vocab]))
	}
	check(f.Close())
	f, err = os.Create(filepath.Join(out, "samples.csv"))
	check(err)
	_, err = fmt.Fprintln(f, "prefix,steps,sample,ns")
	check(err)
	for _, prefix := range []int{0, 16} {
		for rep := -1; rep < samples; rep++ {
			cache = model.NewCache()
			for i := range prefix {
				step(i)
			}
			start := time.Now()
			for i := prefix; i < prefix+16; i++ {
				step(i)
			}
			ns := time.Since(start).Nanoseconds()
			if rep >= 0 {
				_, err = fmt.Fprintf(f, "%d,16,%d,%d\n", prefix, rep+1, ns)
				check(err)
			}
		}
	}
	check(f.Close())
}

// A closure owns a single request's cache in either benchmark mode. The
// previous-revision worker can still build when the new API is absent.
func tokenDecoder(model *nlp.QuantLlama, ctx *backend.Context) func(int) (*tensor.Tensor, error) {
	if os.Getenv("GOAI_QUANT_CPU_APPEND_ONLY") == "1" {
		factory, ok := any(model).(interface {
			NewDecoder(*backend.Context) func(int) (*tensor.Tensor, error)
		})
		if !ok {
			panic("worker has no append-only decoder")
		}
		return factory.NewDecoder(ctx)
	}
	cache := model.NewCache()
	pos := 0
	return func(id int) (*tensor.Tensor, error) {
		t, err := model.DecodeStep(ctx, cache, id, pos)
		if err == nil {
			pos++
		}
		return t, err
	}
}

// concurrent measures independent requests using the same model weights.
// Cache construction, prefix preparation and goroutine startup precede timing.
func concurrent(model *nlp.QuantLlama, ctx *backend.Context, ids []int, out string, samples, streams int) {
	run := func(prefix, steps int, trace []float32) (int64, int64, int64) {
		start := make(chan struct{})
		var ready, done sync.WaitGroup
		ready.Add(streams)
		for s := range streams {
			done.Go(func() {
				decode := tokenDecoder(model, ctx)
				step := func(pos int) *tensor.Tensor {
					y, e := decode(ids[(pos+7*s)%len(ids)])
					check(e)
					return y
				}
				for pos := range prefix {
					step(pos)
				}
				ready.Done()
				<-start
				for j := range steps {
					y := step(prefix + j)
					if trace != nil {
						first := (s*steps + j) * model.Config.Vocab
						copy(trace[first:first+model.Config.Vocab], y.Storage().F32()[y.Offset():])
					}
				}
			})
		}
		ready.Wait()
		u0, s0 := usage()
		begin := time.Now()
		close(start)
		done.Wait()
		ns := time.Since(begin).Nanoseconds()
		u1, s1 := usage()
		return ns, u1 - u0, s1 - s0
	}
	prefixes := []int{0, 16}
	tracePrefix := 0
	if value := os.Getenv("GOAI_QUANT_CPU_BENCH_PREFIX"); value != "" {
		n, err := strconv.Atoi(value)
		if err != nil || n < 0 || n > model.Config.Ctx-len(ids) {
			panic("concurrent prefix outside model context")
		}
		prefixes = []int{n}
		tracePrefix = n
	}
	trace := make([]float32, streams*len(ids)*model.Config.Vocab)
	run(tracePrefix, len(ids), trace)
	f, err := os.Create(filepath.Join(out, "logits.f32"))
	check(err)
	check(binary.Write(f, binary.LittleEndian, trace))
	check(f.Close())
	f, err = os.Create(filepath.Join(out, "samples.csv"))
	check(err)
	_, err = fmt.Fprintln(f, "streams,prefix,steps,sample,ns,user_ns,sys_ns")
	check(err)
	for _, prefix := range prefixes {
		for rep := -1; rep < samples; rep++ {
			ns, user, system := run(prefix, 16, nil)
			if rep >= 0 {
				_, err = fmt.Fprintf(f, "%d,%d,16,%d,%d,%d,%d\n", streams, prefix, rep+1, ns, user, system)
				check(err)
			}
		}
	}
	check(f.Close())
	f, err = os.Create(filepath.Join(out, "idle.csv"))
	check(err)
	_, err = fmt.Fprintln(f, "window,wall_ns,user_ns,sys_ns")
	check(err)
	for window := 1; window <= 2; window++ {
		u0, s0 := usage()
		begin := time.Now()
		time.Sleep(100 * time.Millisecond)
		elapsed := time.Since(begin).Nanoseconds()
		u1, s1 := usage()
		_, err = fmt.Fprintf(f, "%d,%d,%d,%d\n", window, elapsed, u1-u0, s1-s0)
		check(err)
	}
	check(f.Close())
}

func usage() (int64, int64) {
	user, system, err := cputime.Read()
	check(err)
	return user, system
}

// longAttention advances one cache through four prefix lengths. All engines
// consume the same token IDs, cycling the 32-token fixture. Each sample
// starts 16 positions after the previous sample. Logit export is untimed.
func longAttention(model *nlp.QuantLlama, ctx *backend.Context, ids []int, out string, samples int) {
	const steps = 16
	if samples > 6 || model.Config.Ctx < 1024+steps*samples {
		panic("long attention requires at most six samples and room for the final cache window")
	}
	decode := tokenDecoder(model, ctx)

	timings, err := os.Create(filepath.Join(out, "samples.csv"))
	check(err)
	logits, err := os.Create(filepath.Join(out, "logits.f32"))
	check(err)
	_, err = fmt.Fprintln(timings, "prefix,position,steps,sample,ns,user_ns,sys_ns")
	check(err)
	pos := 0
	next := func() *tensor.Tensor {
		t, err := decode(ids[pos%len(ids)])
		check(err)
		pos++
		return t
	}
	var memory *os.File
	if os.Getenv("GOAI_QUANT_CPU_BENCH_MEMORY") == "1" {
		memory, err = os.Create(filepath.Join(out, "memory.csv"))
		check(err)
		_, err = fmt.Fprintln(memory, "prefix,position,heap_allocated,heap_inuse")
		check(err)
	}
	for _, prefix := range []int{32, 128, 512, 1024} {
		for pos < prefix {
			next()
		}
		for sample := 1; sample <= samples; sample++ {
			var trace [steps]*tensor.Tensor
			startPos := pos
			u0, s0 := usage()
			start := time.Now()
			for i := range trace {
				trace[i] = next()
			}
			ns := time.Since(start).Nanoseconds()
			u1, s1 := usage()
			_, err = fmt.Fprintf(timings, "%d,%d,%d,%d,%d,%d,%d\n", prefix, startPos, steps, sample, ns, u1-u0, s1-s0)
			check(err)
			for _, t := range trace {
				check(binary.Write(logits, binary.LittleEndian, t.Storage().F32()[t.Offset():][:model.Config.Vocab]))
			}
		}
		if memory != nil {
			runtime.GC()
			var stats runtime.MemStats
			runtime.ReadMemStats(&stats)
			_, err = fmt.Fprintf(memory, "%d,%d,%d,%d\n", prefix, pos, stats.HeapAlloc, stats.HeapInuse)
			check(err)
			runtime.KeepAlive(next)
		}
	}
	if memory != nil {
		check(memory.Close())
	}
	check(logits.Close())
	check(timings.Close())
}
