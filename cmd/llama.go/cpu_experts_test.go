package main

import (
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestCPUExpertPlacement(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	layouts := map[string]int{}
	for _, tc := range []struct {
		args   []string
		env    string
		value  string
		layers int
	}{
		{nil, "", "", 0}, {[]string{"-cmoe"}, "", "", math.MaxInt}, {[]string{"--cpu-moe"}, "", "", math.MaxInt},
		{[]string{"-ncmoe", "2"}, "", "", 2}, {[]string{"--n-cpu-moe", "1"}, "LLAMA_ARG_N_CPU_MOE", "3", 1},
		{nil, "LLAMA_ARG_CPU_MOE", "true", math.MaxInt}, {nil, "LLAMA_ARG_N_CPU_MOE", "2", 2},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, func(k string) (string, bool) { return tc.value, tc.env != "" && tc.env == k })
		if err != nil || cfg.cpuExpertCount != tc.layers {
			t.Fatalf("%v %s got %d: %v", tc.args, tc.env, cfg.cpuExpertCount, err)
		}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		if prev, ok := layouts[cfg.batchLayout]; ok && prev != min(tc.layers, testutil.Qwen35Fixture.Layers) {
			t.Fatal("calibration key collision")
		}
		layouts[cfg.batchLayout] = min(tc.layers, testutil.Qwen35Fixture.Layers)
		m, err := gpu.ProfileGGUF(raw, cfg.batchOptions...)
		if err != nil || (m.HostExpertBytes > 0) != (tc.layers > 0) {
			t.Fatalf("host bytes %d: %v", m.HostExpertBytes, err)
		}
	}
	for _, args := range [][]string{{"-ncmoe", "-1"}, {"--cpu-moe", "--embedding"}, {"--cpu-moe", "-ngl", "0"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

func TestCPUExpertsOnlyRelieveMetalBudget(t *testing.T) {
	host := planningHost(32)
	host.MetalBudget = 16 * gib
	m := plannerFixture(t)
	m.TrainedContext = 4096
	m.Weights, m.MetalWeights = 18*gib, 18*gib
	cfg := settings{parallel: 1, batchSize: 512}
	if _, err := MakePlan(host, m, nil, cfg); err == nil {
		t.Fatal("all-Metal model exceeded the working set")
	}
	m.HostExpertBytes = 8 * gib
	m.MetalWeights -= m.HostExpertBytes
	if _, err := MakePlan(host, m, nil, cfg); err != nil {
		t.Fatal(err)
	}
	host.HostAvailable = 17 * gib
	if _, err := MakePlan(host, m, nil, cfg); err == nil {
		t.Fatal("host budget ignored CPU expert weights")
	}
}

func TestCPUExpertsRejectDenseModel(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	cfg := settings{cpuExpertCount: 1}
	if err := cfg.loadBatchOptions(raw); err == nil {
		t.Fatal("accepted CPU expert placement for a dense model")
	}
}

func TestExpertTensorOverrides(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const sparse = "^blk[.][13][.]ffn_.*_exps[.]weight$=CPU"
	const first = "^blk[.]0[.]ffn_.*_exps=CPU"
	const third = "^blk[.]3[.]ffn_.*_exps=CPU"
	layouts := map[string]string{}
	for _, tc := range []struct {
		args []string
		env  string
		want []int
		key  string
	}{
		{[]string{"-ot", sparse}, "invalid", []int{1, 3}, "sparse"},
		{nil, sparse, []int{1, 3}, "sparse"},
		{[]string{"--override-tensor", third + ",^blk[.]1[.]ffn_.*_exps=CPU", "-ot", third}, "", []int{1, 3}, "sparse"},
		{[]string{"-ncmoe", "1", "-ot", third}, "", []int{0, 3}, "mixed"},
		{[]string{"-ot", third + "," + first}, "", []int{0, 3}, "mixed"},
		{[]string{"-ot", "_exps=CPU"}, "", []int{0, 1, 2, 3}, "all"},
		{[]string{"-cmoe"}, "", []int{0, 1, 2, 3}, "all"},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, func(k string) (string, bool) { return tc.env, k == "LLAMA_ARG_OVERRIDE_TENSOR" && tc.env != "" })
		if err != nil {
			t.Fatal(err)
		}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatalf("%v: %v", tc.args, err)
		}
		if !slices.Equal(cfg.cpuExpertLayers, tc.want) {
			t.Fatalf("%v selected %v, want %v", tc.args, cfg.cpuExpertLayers, tc.want)
		}
		for key, layout := range layouts {
			if (key == tc.key) != (layout == cfg.batchLayout) {
				t.Fatalf("inconsistent calibration layout for %s and %s", key, tc.key)
			}
		}
		layouts[tc.key] = cfg.batchLayout
	}
	for _, args := range [][]string{
		{"-ot", "=CPU"}, {"-ot", "[=CPU"}, {"-ot", "_exps=GPU"}, {"-ot", "_exps"},
		{"-ot", "never_matches=CPU"}, {"-ot", "gate_exps=CPU"},
		{"-ot", "gate_inp[.]weight=CPU"}, {"-ot", ".*=CPU"},
		{"-ot", sparse, "--embedding"}, {"-ot", sparse, "-ngl", "0"},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment)
		if err == nil && cfg.loadBatchOptions(raw) == nil {
			t.Errorf("accepted %v", args)
		}
	}
}
