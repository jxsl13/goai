package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"runtime/pprof"
	"strconv"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

type greedyCapture struct {
	logits []float64
}

func (s *greedyCapture) Sample(logits []float64) int {
	s.logits = logits
	best := 0
	for i, value := range logits {
		if value > logits[best] {
			best = i
		}
	}
	return best
}

func (s *greedyCapture) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	raw, err := gguf.OpenRaw(os.Args[1])
	check(err)
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if raw.Metadata["general.architecture"] == "qwen2" {
		model, err = nlp.QuantQwen2FromGGUF(raw.Metadata, raw.Tensors)
	}
	check(err)
	defer model.Close()
	backend.SetPreference(backend.CPU)
	data, err := os.ReadFile(os.Args[2])
	check(err)
	var prompts [][]int
	check(json.Unmarshal(data, &prompts))
	samples, err := strconv.Atoi(os.Args[3])
	check(err)
	out, err := os.Create(os.Args[4])
	check(err)
	defer out.Close()
	fmt.Fprintln(out, "tokens,sample,ns,top,sha256")
	if name := os.Getenv("GOAI_CPU_PROFILE"); name != "" {
		profile, err := os.Create(name)
		check(err)
		defer profile.Close()
		check(pprof.StartCPUProfile(profile))
		defer pprof.StopCPUProfile()
	}
	for _, ids := range prompts {
		for rep := 0; rep <= samples; rep++ {
			var sampler greedyCapture
			start := time.Now()
			res, err := model.Generate(ids, 1, &sampler)
			elapsed := time.Since(start)
			check(err)
			if rep == 0 {
				continue
			}
			if rep == 1 {
				logits, err := os.Create(fmt.Sprintf("%s-%d.f64", os.Args[4], len(ids)))
				check(err)
				check(binary.Write(logits, binary.LittleEndian, sampler.logits))
				check(logits.Close())
			}
			sum := sha256.New()
			check(binary.Write(sum, binary.LittleEndian, sampler.logits))
			fmt.Fprintf(out, "%d,%d,%d,%d,%x\n", len(ids), rep, elapsed.Nanoseconds(), res[len(res)-1], sum.Sum(nil))
		}
	}
}
