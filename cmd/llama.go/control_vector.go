package main

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/nlp"
)

// controlVectors holds llama-server's --control-vector options.
type controlVectors struct {
	files []serveScaledFile
	// first and last bound the steered layers, inclusive; values ≤ 0 mean
	// llama.cpp's defaults, layer 1 and the last layer.
	first, last int
}

type serveScaledFile struct {
	path  string
	scale float32
}

// joinLayerRange rewrites llama-server's two-value
// --control-vector-layer-range START END into one flag value, up to "--".
func joinLayerRange(args []string) []string {
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			return append(out, args[i:]...)
		}
		if (arg == "--control-vector-layer-range" || arg == "-control-vector-layer-range") && i+2 < len(args) {
			_, startErr := strconv.Atoi(args[i+1])
			_, endErr := strconv.Atoi(args[i+2])
			if startErr == nil && endErr == nil {
				out = append(out, arg, args[i+1]+" "+args[i+2])
				i += 2
				continue
			}
		}
		out = append(out, arg)
	}
	return out
}

func (c *controlVectors) setRange(value string) error {
	fields := strings.Fields(value)
	if len(fields) != 2 {
		return fmt.Errorf("expected START END")
	}
	first, err1 := strconv.Atoi(fields[0])
	last, err2 := strconv.Atoi(fields[1])
	if err1 != nil || err2 != nil {
		return fmt.Errorf("expected integer START END")
	}
	c.first, c.last = first, last
	return nil
}

// directions reads, scales and sums the control vectors for the model and
// limits them to the layer range, as llama.cpp's common_init does.
func (c controlVectors) directions(meta map[string]any) ([][]float32, error) {
	if len(c.files) == 0 {
		return nil, nil
	}
	arch, _ := meta["general.architecture"].(string)
	layers, _ := metadataInt(meta[arch+".block_count"])
	var sum nlp.ControlVector
	for _, f := range c.files {
		v, err := nlp.ReadControlVectorGGUF(f.path, f.scale)
		if err != nil {
			return nil, fmt.Errorf("llama.go: --control-vector %s: %w", f.path, err)
		}
		if len(v.Directions)-1 > layers {
			return nil, fmt.Errorf("llama.go: --control-vector %s steers layer %d, the model has %d", f.path, len(v.Directions)-1, layers)
		}
		if err := sum.Add(v); err != nil {
			return nil, fmt.Errorf("llama.go: --control-vector %s: %w", f.path, err)
		}
	}
	first, last := c.first, c.last
	if first <= 0 {
		first = 1
	}
	if last <= 0 {
		last = layers
	}
	// The sum is private to this load. Discard inactive layers in place.
	active := false
	for i, dir := range sum.Directions {
		if i < first || i > last || i >= layers || !slices.ContainsFunc(dir, func(v float32) bool { return v != 0 }) {
			sum.Directions[i] = nil
		} else {
			active = true
		}
	}
	if !active {
		return nil, nil
	}
	return sum.Directions, nil
}
