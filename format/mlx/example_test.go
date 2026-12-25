package mlx_test

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
)

// exampleDir writes a tiny MLX checkpoint: one quantized 1x64 matrix with
// scale 0.5 and bias -1, and a float vector.
func exampleDir() string {
	dir, err := os.MkdirTemp("", "mlx-example")
	if err != nil {
		panic(err)
	}
	cfg, _ := json.Marshal(map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4}})
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		panic(err)
	}
	codes := make([]byte, 32) // every weight has code 0x3
	for i := range codes {
		codes[i] = 0x33
	}
	body := append(append(append([]byte{}, codes...), 0x00, 0x3f), 0x80, 0xbf) // bfloat16 0.5 and -1
	body = append(body, make([]byte, 8)...)
	hdr, _ := json.Marshal(map[string]any{
		"proj.weight": map[string]any{"dtype": "U32", "shape": []int{1, 8}, "data_offsets": []int{0, 32}},
		"proj.scales": map[string]any{"dtype": "BF16", "shape": []int{1, 1}, "data_offsets": []int{32, 34}},
		"proj.biases": map[string]any{"dtype": "BF16", "shape": []int{1, 1}, "data_offsets": []int{34, 36}},
		"vision.bias": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int{36, 44}},
	})
	file := append(binary.LittleEndian.AppendUint64(nil, uint64(len(hdr))), hdr...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), append(file, body...), 0o644); err != nil {
		panic(err)
	}
	return dir
}

func ExampleOpen() {
	dir := exampleDir()
	defer os.RemoveAll(dir)
	ck, err := mlx.Open(dir)
	if err != nil {
		panic(err)
	}
	w := ck.Tensors["proj.weight"]
	vals, err := w.Dequantize()
	if err != nil {
		panic(err)
	}
	fmt.Println(gguf.QuantType(w.GGType) == gguf.MLX4, w.Shape, vals.Storage().F32()[0])
	// Output: true (1, 64) 0.5
}

func ExampleCheckpoint() {
	dir := exampleDir()
	defer os.RemoveAll(dir)
	ck, err := mlx.Open(dir)
	if err != nil {
		panic(err)
	}
	// The scales and biases are folded into proj.weight.
	fmt.Println(len(ck.Tensors), ck.Config["quantization"].(map[string]any)["bits"])
	// Output: 2 4
}

func ExampleOption() {
	dir := exampleDir()
	defer os.RemoveAll(dir)
	textOnly := mlx.WithTensorFilter(func(name string) bool { return !strings.HasPrefix(name, "vision.") })
	ck, err := mlx.Open(dir, textOnly)
	if err != nil {
		panic(err)
	}
	_, hasVision := ck.Tensors["vision.bias"]
	fmt.Println(len(ck.Tensors), hasVision)
	// Output: 1 false
}
