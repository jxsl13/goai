package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	if len(os.Args) != 5 {
		fmt.Fprintln(os.Stderr, "usage: goai-worker model.gguf tokens.txt output-dir samples")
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
