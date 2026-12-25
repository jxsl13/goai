package gpu

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
)

func TestDeepSeekMetalCacheOptionsRejectOtherFamilies(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "llama"}}}
	for _, option := range []MetalGGUFOption{WithFullMetalGGUFKV(), WithFullF16MetalGGUFKV(), WithFloatLatentMetalGGUFKV(), WithDeepSeekPrefixCache()} {
		if _, err := NewMetalFromGGUF(raw, 16, option); err == nil || !strings.Contains(err.Error(), "KV cache option") {
			t.Fatalf("unexpected cache selection result: %v", err)
		}
	}
}

func TestReconstructedBatchRejectsIncompatibleLayout(t *testing.T) {
	for _, tc := range []struct {
		name, arch string
		option     MetalBatchOption
	}{
		{"dense", "llama", nil}, {"paged", "deepseek2", WithMetalKVPoolTokens(64)}, {"q8", "deepseek2", WithMetalKVQ8()}, {"disk", "deepseek2", WithMetalKVDiskCache("unused", 0, 0)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": tc.arch}}}
			opts := []MetalBatchOption{WithMetalReconstructedMLA()}
			if tc.option != nil {
				opts = append(opts, tc.option)
			}
			if _, err := ProfileGGUF(raw, opts...); err == nil || !strings.Contains(err.Error(), "contiguous F16 KV") {
				t.Fatalf("profile: %v", err)
			}
			if _, err := NewBatchedMetalFromGGUF(raw, 1, 64, opts...); err == nil || !strings.Contains(err.Error(), "contiguous F16 KV") {
				t.Fatalf("decoder: %v", err)
			}
		})
	}
}

func TestGGUFDispatchUnknownArchitecture(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "unrecognized"}}}
	for _, tc := range []struct {
		backend  backend.Name
		load     func(*gguf.RawFileHandle, int) (*Decoder, error)
		families []string
	}{
		{backend.Metal, func(r *gguf.RawFileHandle, n int) (*Decoder, error) { return NewMetalFromGGUF(r, n) },
			[]string{"deepseek2", "gemma3", "gemma4", "gpt-oss", "granite", "hunyuan-dense", "inkling2_loop", "k2-horizon", "lfm2", "lfm2moe", "lfm3", "llama", "mixtral", "nemotron_h_moe", "paddleocr", "phi3", "qwen2", "qwen2moe", "qwen3", "qwen35", "qwen35moe", "qwen3moe", "qwen3vl", "spark2_5"}},
		{backend.CUDA, NewCUDAFromGGUF, []string{"granite", "llama", "paddleocr", "phi3", "qwen2", "qwen3", "qwen3vl"}},
		{backend.Vulkan, NewVulkanFromGGUF, []string{"granite", "llama", "paddleocr", "phi3", "qwen2", "qwen3", "qwen35", "qwen3vl"}},
	} {
		t.Run(string(tc.backend), func(t *testing.T) {
			if _, err := tc.load(raw, 0); err == nil || !strings.Contains(err.Error(), `architecture "unrecognized"`) ||
				!strings.HasSuffix(err.Error(), strings.Join(tc.families, ", ")) {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestGPUFromGGUFConstructorsAreDispatched(t *testing.T) {
	files, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	registered := map[string]bool{}
	declared := map[string]bool{}
	for _, file := range files {
		name := file.Name()
		if file.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(token.NewFileSet(), name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				name := d.Name.Name
				if d.Recv == nil && strings.HasPrefix(name, "New") && strings.HasSuffix(name, "FromGGUF") {
					declared[name] = true
				}
			case *ast.GenDecl:
				if name != "gguf_dispatch.go" || d.Tok != token.VAR {
					continue
				}
				for _, spec := range d.Specs {
					v := spec.(*ast.ValueSpec)
					key := v.Names[0].Name
					if key != "metalGGUFDecoders" && key != "batchedMetalGGUFDecoders" && key != "batchedCUDAGGUFDecoders" && key != "denseGPUDecoders" && key != "vulkanGGUFDecoders" {
						continue
					}
					for _, value := range v.Values {
						ast.Inspect(value, func(node ast.Node) bool {
							if id, ok := node.(*ast.Ident); ok {
								registered[id.Name] = true
							}
							return true
						})
					}
				}
			}
		}
	}
	for _, entry := range []string{"NewMetalFromGGUF", "NewBatchedMetalFromGGUF", "NewMetalEncoderFromGGUF", "NewCUDAFromGGUF", "NewBatchedCUDAFromGGUF", "NewVulkanFromGGUF"} {
		delete(declared, entry)
	}
	for name := range declared {
		if !registered[name] {
			t.Errorf("%s is missing from the GGUF dispatch tables", name)
		}
	}
}
