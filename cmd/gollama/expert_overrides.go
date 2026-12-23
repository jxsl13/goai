package main

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
)

type expertOverrides []*regexp.Regexp

func (o *expertOverrides) add(value string) error {
	for rule := range strings.SplitSeq(value, ",") {
		pattern, device, ok := strings.Cut(rule, "=")
		if !ok || pattern == "" || device != "CPU" {
			return fmt.Errorf("expected a nonempty tensor pattern followed by =CPU, got %q", rule)
		}
		re, err := regexp.Compile(pattern)
		if err != nil {
			return err
		}
		*o = append(*o, re)
	}
	return nil
}

// resolve reduces all spellings to the same ordered set before calibration.
// The host kernel consumes the gate, up and down projections as one group.
func (o expertOverrides) resolve(raw *gguf.RawFileHandle, first int) ([]int, error) {
	if len(o) == 0 && first == 0 {
		return nil, nil
	}
	if raw.Metadata["general.architecture"] != "qwen35moe" {
		return nil, fmt.Errorf("gollama: CPU expert placement requires qwen35moe")
	}
	blocks, ok := metadataInt(raw.Metadata["qwen35moe.block_count"])
	draft, _ := metadataInt(raw.Metadata["qwen35moe.nextn_predict_layers"])
	if !ok || blocks <= draft || blocks-draft > len(raw.Tensors) {
		return nil, fmt.Errorf("gollama: invalid Qwen MoE target depth")
	}
	matched := make(map[string]bool)
	for _, re := range o {
		found := false
		for name := range raw.Tensors {
			if re.MatchString(name) {
				matched[name] = true
				found = true
			}
		}
		if !found {
			return nil, fmt.Errorf("gollama: --override-tensor %q matched no tensors", re)
		}
	}
	var layers []int
	for i := range blocks - draft {
		prefix := fmt.Sprintf("blk.%d.ffn_", i)
		count := 0
		for _, suffix := range []string{"gate_exps.weight", "up_exps.weight", "down_exps.weight"} {
			name := prefix + suffix
			if matched[name] {
				count++
				delete(matched, name)
			}
		}
		if i < first || count == 3 {
			layers = append(layers, i)
			delete(matched, prefix+"gate_inp.weight")
		} else if count != 0 {
			return nil, fmt.Errorf("gollama: --override-tensor must place gate, up and down experts together in block %d", i)
		}
	}
	for name := range matched {
		return nil, fmt.Errorf("gollama: --override-tensor cannot move %q independently, only target routed expert groups can run on CPU", name)
	}
	return layers, nil
}

// cpuFFNLayers lists the first n dense blocks for --n-cpu-ffn. Like
// llama.cpp, a count past the model depth places every block.
func cpuFFNLayers(raw *gguf.RawFileHandle, n int) ([]int, error) {
	if n == 0 {
		return nil, nil
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	if _, ok := raw.Tensors["blk.0.ffn_gate_exps.weight"]; ok || arch == "qwen35moe" {
		return nil, fmt.Errorf("gollama: --n-cpu-ffn places dense FFN weights; use --n-cpu-moe for MoE experts")
	}
	blocks, ok := metadataInt(raw.Metadata[arch+".block_count"])
	if !ok || blocks < 1 {
		return nil, fmt.Errorf("gollama: --n-cpu-ffn needs the model's block count")
	}
	layers := make([]int, min(n, blocks))
	for i := range layers {
		layers[i] = i
	}
	return layers, nil
}
