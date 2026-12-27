package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/nlp"
)

// isMLXCheckpoint reports whether path is a folder holding an MLX checkpoint:
// a config.json next to safetensors files.
func isMLXCheckpoint(path string) bool {
	info, err := os.Stat(path)
	if err != nil || !info.IsDir() {
		return false
	}
	if _, err := os.Stat(filepath.Join(path, "config.json")); err != nil {
		return false
	}
	matches, _ := filepath.Glob(filepath.Join(path, "*.safetensors"))
	return len(matches) > 0
}

// servedModelName is the default model name: the file name without its
// extension, or the whole name of an MLX checkpoint folder, whose dots
// ("Qwen3.5-9B-4bit") are not an extension.
func servedModelName(path string) string {
	if isMLXCheckpoint(path) {
		return filepath.Base(path)
	}
	return strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
}

// openMLXCheckpoint presents an MLX checkpoint folder as the GGUF file that
// llama.cpp's converter would write for it, held in memory: the weights keep
// MLX's 4-bit format, and the tokenizer, end-of-turn token and chat template
// come from tokenizer.json, tokenizer_config.json and chat_template.jinja.
// Only dense Qwen3.5 checkpoints are supported.
func openMLXCheckpoint(dir string) (*gguf.RawFileHandle, error) {
	// Multimodal checkpoints carry a vision tower that the text decoder does not use.
	ck, err := mlx.Open(dir, mlx.WithTensorFilter(func(name string) bool {
		return !strings.Contains(name, "vision") && !strings.Contains(name, "visual")
	}))
	if err != nil {
		return nil, fmt.Errorf("gollama: %w", err)
	}
	meta, tensors, err := nlp.Qwen35GGUFFromMLX(ck)
	if err != nil {
		return nil, fmt.Errorf("gollama: MLX checkpoint %s: %w", dir, err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("gollama: MLX checkpoint tokenizer: %w", err)
	}
	vocab := 0
	if embed, ok := tensors["token_embd.weight"]; ok && len(embed.Shape) == 2 {
		vocab = embed.Shape[0]
	}
	tokenizer, err := nlp.BPEGGUFMetadataFromJSON(data, vocab)
	if err != nil {
		return nil, fmt.Errorf("gollama: MLX checkpoint tokenizer: %w", err)
	}
	for key, value := range tokenizer {
		meta[key] = value
	}
	if err := addMLXTokenizerConfig(meta, dir); err != nil {
		return nil, err
	}
	meta["general.name"] = filepath.Base(dir)
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Metadata: meta, Tensors: tensors}}, nil
}

// addMLXTokenizerConfig sets the special-token ids and the chat template.
func addMLXTokenizerConfig(meta map[string]any, dir string) error {
	var cfg struct {
		BOS          any    `json:"bos_token"`
		EOS          any    `json:"eos_token"`
		Pad          any    `json:"pad_token"`
		AddBOS       *bool  `json:"add_bos_token"`
		ChatTemplate string `json:"chat_template"`
	}
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("gollama: MLX checkpoint tokenizer config: %w", err)
	}
	if err == nil {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return fmt.Errorf("gollama: MLX checkpoint tokenizer_config.json: %w", err)
		}
	}
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	for key, value := range map[string]any{
		"tokenizer.ggml.bos_token_id":     cfg.BOS,
		"tokenizer.ggml.eos_token_id":     cfg.EOS,
		"tokenizer.ggml.padding_token_id": cfg.Pad,
	} {
		// Tokens appear as plain strings or as {"content": ...} objects.
		text, _ := value.(string)
		if object, ok := value.(map[string]any); ok {
			text, _ = object["content"].(string)
		}
		if text == "" {
			continue
		}
		id := slices.Index(tokens, any(text))
		if id < 0 {
			return fmt.Errorf("gollama: MLX checkpoint names %q as a special token, but the vocabulary lacks it", text)
		}
		meta[key] = uint32(id)
	}
	if cfg.AddBOS != nil {
		meta["tokenizer.ggml.add_bos_token"] = *cfg.AddBOS
	}
	template, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	switch {
	case err == nil:
		meta["tokenizer.chat_template"] = string(template)
	case !errors.Is(err, os.ErrNotExist):
		return fmt.Errorf("gollama: MLX checkpoint chat template: %w", err)
	case cfg.ChatTemplate != "":
		meta["tokenizer.chat_template"] = cfg.ChatTemplate
	}
	return nil
}

// mlxFingerprint identifies an MLX checkpoint for the calibration cache. It
// hashes the JSON files whole and, for each safetensors file, its size and
// the first and last 64 KiB, which hold the header and the final tensors.
func mlxFingerprint(dir string) ([sha256.Size]byte, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	digest := sha256.New()
	const sample = 64 << 10
	for _, entry := range entries { // ReadDir sorts by name
		name := entry.Name()
		if !strings.HasSuffix(name, ".json") && !strings.HasSuffix(name, ".safetensors") && !strings.HasSuffix(name, ".jinja") {
			continue
		}
		path := filepath.Join(dir, name)
		// Hugging Face snapshots link checkpoint files to shared blobs.
		// Check the target before opening so special files cannot block.
		target, err := os.Stat(path)
		if err != nil {
			return [sha256.Size]byte{}, err
		}
		if !target.Mode().IsRegular() {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			return [sha256.Size]byte{}, err
		}
		info, err := f.Stat()
		if err == nil {
			io.WriteString(digest, name)
			binary.Write(digest, binary.LittleEndian, info.Size())
			if !strings.HasSuffix(name, ".safetensors") || info.Size() <= 2*sample {
				_, err = io.Copy(digest, f)
			} else if _, err = io.Copy(digest, io.NewSectionReader(f, 0, sample)); err == nil {
				_, err = io.Copy(digest, io.NewSectionReader(f, info.Size()-sample, sample))
			}
		}
		f.Close()
		if err != nil {
			return [sha256.Size]byte{}, err
		}
	}
	return [sha256.Size]byte(digest.Sum(nil)), nil
}
