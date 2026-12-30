package gpu

import (
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQwen35Q8BlockMatrices(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: map[string]gguf.QuantTensor{
		"output.weight":              {Shape: tensor.Shape{248320, 2048}, GGType: uint32(gguf.Q6_K)},
		"blk.0.ffn_gate_exps.weight": {Shape: tensor.Shape{256, 512, 2048}, GGType: uint32(gguf.Q4_K)},
		"blk.0.ffn_gate_inp.weight":  {Shape: tensor.Shape{256, 2048}, GGType: uint32(gguf.F32)},
	}}}
	if qwen35Q8BlockMatrices(raw) {
		t.Fatal("no dense Q8 projections")
	}
	raw.Tensors["blk.0.attn_qkv.weight"] = gguf.QuantTensor{Shape: tensor.Shape{8192, 2048}, GGType: uint32(gguf.Q8_0)}
	if !qwen35Q8BlockMatrices(raw) {
		t.Fatal("eligible projection rejected")
	}
	for _, q := range []gguf.QuantTensor{
		{Shape: tensor.Shape{2048, 4096}, GGType: uint32(gguf.Q4_K)},
		{Shape: tensor.Shape{520, 2048}, GGType: uint32(gguf.Q8_0)},
		{Shape: tensor.Shape{1024, 512}, GGType: uint32(gguf.Q8_0)},
	} {
		raw.Tensors["blk.1.ssm_out.weight"] = q
		if qwen35Q8BlockMatrices(raw) {
			t.Fatalf("unqualified %v projection of type %d", q.Shape, q.GGType)
		}
	}
}

func TestQwen35MLX4Experts(t *testing.T) {
	banks := make(map[string]gguf.QuantTensor)
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: banks}}
	for _, part := range []string{"gate", "up", "down"} {
		banks["blk.0.ffn_"+part+"_exps.weight"] = gguf.QuantTensor{GGType: uint32(gguf.MLX4)}
	}
	if !qwen35MLX4Experts(raw, 1) || qwen35MLX4Experts(raw, 2) {
		t.Fatal("expected exactly one complete MLX4 layer")
	}
	banks["blk.0.ffn_down_exps.weight"] = gguf.QuantTensor{GGType: uint32(gguf.Q8_0)}
	if qwen35MLX4Experts(raw, 1) {
		t.Fatal("accepted a mixed expert bank")
	}
}

func TestQwen35MLX4Gates(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: map[string]gguf.QuantTensor{
		"blk.0.ffn_gate.weight": {GGType: uint32(gguf.MLX4)},
		"blk.1.ffn_gate.weight": {GGType: uint32(gguf.MLX4)},
	}}}
	if !qwen35MLX4Gates(raw, 2) || qwen35MLX4Gates(raw, 3) || qwen35MLX4Gates(raw, 0) {
		t.Fatal("expected exactly two complete MLX4 layers")
	}
	raw.Tensors["blk.1.ffn_gate.weight"] = gguf.QuantTensor{GGType: uint32(gguf.IQ4_XS)}
	if qwen35MLX4Gates(raw, 2) {
		t.Fatal("accepted mixed MLX4 and IQ4_XS gates")
	}
}
