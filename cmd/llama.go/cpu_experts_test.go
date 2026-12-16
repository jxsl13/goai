package main

import (
	"io"
	"math"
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
		if err != nil || cfg.cpuExpertLayers != tc.layers {
			t.Fatalf("%v %s got %d: %v", tc.args, tc.env, cfg.cpuExpertLayers, err)
		}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		if prev, ok := layouts[cfg.batchLayout]; ok && prev != tc.layers {
			t.Fatal("calibration key collision")
		}
		layouts[cfg.batchLayout] = tc.layers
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
	cfg := settings{cpuExpertLayers: 1}
	if err := cfg.loadBatchOptions(raw); err == nil {
		t.Fatal("accepted CPU expert placement for a dense model")
	}
}
