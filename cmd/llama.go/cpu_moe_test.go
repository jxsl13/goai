package main

import (
	"io"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// TestCPUMoESettings reads --cpu-moe and --n-cpu-moe as llama-server does:
// the union of both, from flags, aliases or the environment.
func TestCPUMoESettings(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  map[string]string
		want int
	}{
		{nil, nil, 0},
		{[]string{"--n-cpu-moe", "3"}, nil, 3},
		{[]string{"-ncmoe", "5"}, nil, 5},
		{[]string{"--cpu-moe"}, nil, math.MaxInt32},
		{[]string{"-cmoe", "--n-cpu-moe", "2"}, nil, math.MaxInt32},
		{nil, map[string]string{"LLAMA_ARG_N_CPU_MOE": "4"}, 4},
		{nil, map[string]string{"LLAMA_ARG_CPU_MOE": "1"}, math.MaxInt32},
		{nil, map[string]string{"LLAMA_ARG_CPU_MOE": "0"}, 0},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, func(name string) (string, bool) {
			v, ok := tc.env[name]
			return v, ok
		})
		if err != nil {
			t.Fatalf("%v %v: %v", tc.args, tc.env, err)
		}
		if cfg.cpuMoE != tc.want {
			t.Fatalf("%v %v: %d CPU expert layers, want %d", tc.args, tc.env, cfg.cpuMoE, tc.want)
		}
	}
	if _, err := parseSettings([]string{"-m", "fixture.gguf", "--n-cpu-moe", "-1"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("a negative --n-cpu-moe was accepted")
	}
}

// TestCPUMoEAdapterOptions adds host experts only for models with expert
// banks and makes them part of the calibration layout.
func TestCPUMoEAdapterOptions(t *testing.T) {
	for _, tc := range []struct {
		path    func(testing.TB) string
		options int
	}{
		{testutil.WriteQwen35MoEGGUF, 1},
		{testutil.WriteQwen35GGUF, 0},
	} {
		raw, err := gguf.OpenRawModel(tc.path(t))
		if err != nil {
			t.Fatal(err)
		}
		cfg := settings{cpuMoE: 2}
		err = cfg.loadAdapters(raw)
		raw.Close()
		if err != nil {
			t.Fatal(err)
		}
		if len(cfg.adapterOptions) != tc.options {
			t.Fatalf("%d adapter options, want %d", len(cfg.adapterOptions), tc.options)
		}
		other := settings{cpuMoE: 3}
		raw, _ = gguf.OpenRawModel(tc.path(t))
		err = other.loadAdapters(raw)
		raw.Close()
		if err != nil {
			t.Fatal(err)
		}
		if tc.options > 0 && other.adapterLayout == cfg.adapterLayout {
			t.Fatal("the calibration layout ignores the CPU expert layers")
		}
	}
}
