//go:build ignore

// Standalone trained DeepSeek-V2 CPU generation and logit probe.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"time"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

type sample struct {
	Digests []string
	Tokens  []int
}

func (s *sample) SampleWithHistory(logits []float64, _ []int) int { return s.Sample(logits) }
func (s *sample) Sample(logits []float64) int {
	raw := make([]byte, 0, len(logits)*4)
	best := 0
	for i, v := range logits {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			panic("nonfinite")
		}
		if v > logits[best] {
			best = i
		}
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(float32(v)))
	}
	s.Digests = append(s.Digests, fmt.Sprintf("%x", sha256.Sum256(raw)))
	s.Tokens = append(s.Tokens, best)
	return best
}
func main() {
	if len(os.Args) != 2 {
		panic("usage: deepseek MODEL.gguf")
	}
	raw, e := gguf.OpenRawModel(os.Args[1], gguf.LoadMmap)
	if e != nil {
		panic(e)
	}
	defer raw.Close()
	m, e := nlp.QuantModelFromGGUF(raw)
	if e != nil {
		panic(e)
	}
	defer m.Close()
	fmt.Fprintln(os.Stderr, backend.Default().Name(), raw.Metadata["deepseek2.expert_count"], raw.Metadata["deepseek2.expert_used_count"])
	t0 := time.Now()
	warm := new(sample)
	_, e = m.Generate([]int{120}, 1, warm)
	if e != nil {
		panic(e)
	}
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		panic(err)
	}
	fmt.Fprintln(os.Stderr, "first generation + tokenizer", time.Since(t0))
	for _, prompt := range []string{"What is the capital of France?", "Write a simple Go function."} {
		tokens := tok.Encode(prompt)
		s := new(sample)
		t := time.Now()
		_, e = m.Generate(tokens, 24, s)
		if e != nil {
			panic(e)
		}
		if err := json.NewEncoder(os.Stdout).Encode(map[string]any{"s": time.Since(t).Seconds(), "prompt": tokens, "out": s.Tokens, "hashes": s.Digests}); err != nil {
			panic(err)
		}
	}
}
