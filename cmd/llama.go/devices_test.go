package main

import (
	"bytes"
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestDeviceDiscoveryWithoutCheckpoint(t *testing.T) {
	cfg, err := parseSettings([]string{"--list-devices"}, io.Discard, noEnvironment)
	if err != nil || !cfg.listDevices {
		t.Fatalf("standalone device discovery: list=%t, err=%v", cfg.listDevices, err)
	}
	var out bytes.Buffer
	listOffloadDevices(&out)
	_, registered := backend.Get(backend.Metal)
	if !strings.HasPrefix(out.String(), "Available devices:\n") || strings.Contains(out.String(), metalDeviceID) != registered {
		t.Fatalf("device discovery with Metal registered=%t printed %q", registered, out.String())
	}
}

func TestExplicitMetalDevice(t *testing.T) {
	env := func(key string) (string, bool) { return metalDeviceID, key == "LLAMA_ARG_DEVICE" }
	for _, args := range [][]string{
		{"--model", "test.gguf"},
		{"--model", "test.gguf", "--device", metalDeviceID},
		{"--model", "test.gguf", "-dev", metalDeviceID},
	} {
		cfg, err := parseSettings(args, io.Discard, env)
		if err != nil || cfg.device != metalDeviceID {
			t.Fatalf("parse device from %v: got %q, err=%v", args, cfg.device, err)
		}
	}
	for _, device := range []string{"none", "CUDA0", "MTL0,MTL1"} {
		if _, err := parseSettings([]string{"--model", "test.gguf", "--device", device}, io.Discard, env); err == nil {
			t.Fatalf("accepted unavailable offload selection %q", device)
		}
	}
}
