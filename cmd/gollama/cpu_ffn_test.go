package main

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func denseFFNFixture(t *testing.T, layers int) *gguf.RawFileHandle {
	t.Helper()
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: layers, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, 42)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	types := make(map[string]gguf.QuantType)
	for name, tensor := range tensors {
		if tensor.Ndim() == 2 {
			types[name] = gguf.Q8_0
		}
	}
	path := filepath.Join(t.TempDir(), "dense.gguf")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, types); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw
}

// --n-cpu-ffn N places the first N dense blocks, clamped to the depth,
// and moves their bytes out of the Metal weights.
func TestCPUFFNPlacement(t *testing.T) {
	raw := denseFFNFixture(t, 3)
	all, err := gpu.ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	layouts := map[string]bool{}
	for _, tc := range []struct {
		args       []string
		env, value string
		want       []int
	}{
		{nil, "", "", nil}, {[]string{"-ncffn", "2"}, "", "", []int{0, 1}},
		{[]string{"--n-cpu-ffn", "9"}, "", "", []int{0, 1, 2}}, {nil, "LLAMA_ARG_N_CPU_FFN", "1", []int{0}},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, func(k string) (string, bool) { return tc.value, tc.env != "" && tc.env == k })
		if err != nil {
			t.Fatalf("%v: %v", tc.args, err)
		}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(cfg.cpuFFNLayers, tc.want) {
			t.Fatalf("%v %s: layers %v, want %v", tc.args, tc.env, cfg.cpuFFNLayers, tc.want)
		}
		if layouts[cfg.batchLayout] {
			t.Fatalf("%v: calibration key collision", tc.args)
		}
		layouts[cfg.batchLayout] = true
		m, err := gpu.ProfileGGUF(raw, cfg.batchOptions...)
		if err != nil {
			t.Fatal(err)
		}
		if (m.HostExpertBytes > 0) != (len(tc.want) > 0) || m.MetalWeights+m.HostExpertBytes > all.MetalWeights {
			t.Fatalf("%v: host %d, Metal %d of %d", tc.args, m.HostExpertBytes, m.MetalWeights, all.MetalWeights)
		}
	}
	for _, args := range [][]string{{"-ncffn", "-1"}, {"-ncffn", "1", "--embedding"}, {"-ncffn", "1", "-ngl", "0"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

// MoE checkpoints keep their experts on --n-cpu-moe.
func TestCPUFFNRejectsMoE(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	cfg, err := parseSettings([]string{"-m", "fixture", "-ncffn", "1"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.loadBatchOptions(raw); err == nil {
		t.Fatal("MoE model accepted --n-cpu-ffn")
	}
}
