//go:build darwin && cgo

package llamagpu

import (
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
)

// TestDenseLlamaCheckpoint compares real float32 decoder forwards using
// the same token IDs and checkpoint as testdata/bench_smollm2_dense.py.
func TestDenseLlamaCheckpoint(t *testing.T) {
	dir, out := os.Getenv("GOAI_DENSE_MODEL"), os.Getenv("GOAI_DENSE_MODEL_OUT")
	if testing.Short() || dir == "" || out == "" {
		t.Skip("set GOAI_DENSE_MODEL and GOAI_DENSE_MODEL_OUT for a trained comparison")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	config, err := os.ReadFile(filepath.Join(dir, "config.json"))
	check(err)
	cfg, err := nlp.LlamaConfigFromHF(config)
	check(err)
	cfg.Ctx = 256
	weights, _, err := safetensors.LoadFile(filepath.Join(dir, "model.safetensors"))
	check(err)
	model, err := nlp.LlamaFromHF(weights, cfg)
	check(err)
	d, err := New(model)
	check(err)
	defer d.Release()
	path := os.Getenv("GOAI_DENSE_PROMPTS")
	if path == "" {
		path = filepath.Join("..", "testdata", "smollm2_dense_prompts.json")
	}
	data, err := os.ReadFile(path)
	check(err)
	var prompts []struct{ IDs []int }
	check(json.Unmarshal(data, &prompts))
	if len(prompts) == 0 {
		t.Fatal("empty prompt fixture")
	}
	check(os.MkdirAll(out, 0755))
	logits, err := os.Create(filepath.Join(out, "logits.f32"))
	check(err)
	defer func() { check(logits.Close()) }()
	traces := [][]string{{"prompt", "prompt_tokens", "greedy_ids"}}
	lengths := []int{1, 8, 17, 32, 64, 128}
	repeat := func(ids []int, n int) []int {
		t.Helper()
		if len(ids) == 0 {
			t.Fatal("empty token sequence")
		}
		x := make([]int, n)
		for i := range x {
			x[i] = ids[i%len(ids)]
		}
		return x
	}
	for i, prompt := range prompts {
		tokens := repeat(prompt.IDs, 128)
		for _, n := range lengths {
			last, err := d.StepNLast(tokens[:n], 0)
			check(err)
			for _, v := range last {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("nonfinite logit in prompt %d, length %d", i, n)
				}
			}
			check(binary.Write(logits, binary.LittleEndian, last))
			ids := make([]string, 16)
			for j := range ids {
				token := slices.Index(last, slices.Max(last))
				ids[j] = strconv.Itoa(token)
				if j+1 < len(ids) {
					last, err = d.Step(token, n+j)
					check(err)
				}
			}
			traces = append(traces, []string{strconv.Itoa(i), strconv.Itoa(n), strings.Join(ids, " ")})
		}
	}
	writeCSV := func(name string, rows [][]string) {
		t.Helper()
		f, err := os.Create(filepath.Join(out, name))
		check(err)
		err = csv.NewWriter(f).WriteAll(rows)
		closeErr := f.Close()
		check(err)
		check(closeErr)
	}
	writeCSV("traces.csv", traces)
	samples := [][]string{{"workload", "sample", "ns_per_forward"}}
	tokens := repeat(prompts[0].IDs, 128)
	for _, n := range append(lengths, 0) {
		name := "pp" + strconv.Itoa(n)
		if n == 0 {
			name = "tg32"
		}
		run := func() {
			t.Helper()
			if n == 0 {
				for pos, token := range tokens[:32] {
					check(d.stepInto(token, pos))
				}
				return
			}
			check(d.stepNInto(tokens[:n], 0, true, nil))
		}
		warm := time.Now()
		for i := 0; i < 2 || time.Since(warm) < 75*time.Millisecond; i++ {
			run()
		}
		for j := 1; j <= 7; j++ {
			start := time.Now()
			run()
			ns := time.Since(start).Nanoseconds()
			samples = append(samples, []string{name, strconv.Itoa(j), strconv.FormatInt(ns, 10)})
		}
	}
	writeCSV("samples.csv", samples)
}
