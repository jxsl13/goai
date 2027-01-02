package gpu

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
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
			[]string{"deepseek2", "gemma3", "gemma4", "gpt-oss", "granite", "hunyuan-dense", "inkling2_loop", "k2-horizon", "lfm2", "lfm2moe", "lfm3", "llama", "mixtral", "nemotron", "nemotron_h", "nemotron_h_moe", "paddleocr", "phi3", "qwen2", "qwen2moe", "qwen3", "qwen35", "qwen35moe", "qwen3moe", "qwen3vl", "spark2_5"}},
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

func TestDenseNemotronHMemory(t *testing.T) {
	raw := testutil.DenseNemotronHFixture(t)
	m, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	// Only the middle layer stores keys and values, one 64-wide KV head.
	// One active history is retained alongside the state matrix. The
	// second history is scratch for the next chunk.
	const history = 2 * (32 + 2*2*128) * 4
	const state = 32 * 128 * 4
	if m.StatePerStream != state+2*history || m.singleHistory != state+history ||
		m.stateBytes(1) != 2*state+3*history {
		t.Fatalf("Nemotron-H recurrent bytes: live %d, snapshot %d", m.StatePerStream, m.singleHistory)
	}
	if m.architecture != "nemotron_h" || m.Batchable || m.TrainedContext != 64 || m.StatePerStream == 0 || m.KVBytes(false) != 2*64*2 {
		t.Fatalf("unexpected Nemotron-H memory profile: %+v", m)
	}
}

func TestNemotronHContiguousLimit(t *testing.T) {
	raw := testutil.DenseNemotronHFixture(t)
	// The largest layer needs eight 128-wide heads per key and value.
	// Four such layers fit the working set, but a full 2^20 rows would
	// require exactly 2^31 bytes in each buffer.
	raw.Metadata["nemotron_h.context_length"] = uint32(1 << 20)
	model, w, err := loadNemotronHMetalWeights(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	w.HeadDim = 128
	layout := nemotronHMetalLayoutFor(w)
	layout.heads, layout.kvHeads, layout.totalKVHeads = 40, 8, 32
	m, err := nemotronHMemoryProfile(raw, w, layout)
	if err != nil {
		t.Fatal(err)
	}
	req := MetalMemoryRequest{Slots: 1, ScratchRows: 512, Budget: 32 << 30}
	fit, err := m.PlanMetalMemory(req)
	if err != nil || fit.Context != (1<<20)-1 || m.TrainedContext != 1<<20 {
		t.Fatalf("auto context %d trained %d: %v", fit.Context, m.TrainedContext, err)
	}
	req.Context = 1 << 20
	if _, err := m.PlanMetalMemory(req); err == nil {
		t.Fatal("oversized contiguous cache accepted")
	}
}

func TestNemotronHCheckpointCuts(t *testing.T) {
	for _, tc := range []struct {
		n, limit, interval int
		want               []int
	}{
		{639, 2, 512, []int{575}}, {640, 2, 512, []int{512, 576}},
		{1792, 2, 512, []int{1024, 1536, 1728}},
		{1792, 1, 512, []int{1536, 1728}},
		{1792, 0, 512, []int{1728}},
		{1792, 2, 1024, []int{1024, 1728}},
		{4096, 2, 512, []int{3072, 3584, 4032}},
	} {
		s := singleSequence{branch: make([]int, tc.n-nemotronBranchRows), interval: tc.interval, periodicLimit: tc.limit}
		var got []int
		for start := 0; start < tc.n-1; start += nemotronChunkRows {
			if cut := s.checkpointCut(start, min(tc.n-1, start+nemotronChunkRows)); cut != 0 {
				got = append(got, cut)
			}
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("%+v got %v", tc, got)
		}
	}
}
