package nlp_test

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func checkQuantGGUFDispatch[M nlp.QuantModel](t *testing.T, raw *gguf.RawFile) {
	t.Helper()
	loaded, err := nlp.QuantModelFromGGUF(&gguf.RawFileHandle{RawFile: raw})
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	if _, ok := loaded.(M); !ok {
		var want M
		t.Fatalf("GGUF dispatch returned %T, want %T", loaded, want)
	}
}

func TestQuantGGUFDispatchUnknownArchitecture(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "unrecognized"}}}
	_, err := nlp.QuantModelFromGGUF(raw)
	if err == nil || !strings.Contains(err.Error(), `architecture "unrecognized"`) ||
		!strings.Contains(err.Error(), "deepseek2, deepseek4, falcon, gemma") || !strings.HasSuffix(err.Error(), "qwen35, qwen35moe, qwen3moe, qwen3vl, qwen4exp, spark2_5, stablelm, starcoder2") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func ExampleQuantModel() {
	var fixture bytes.Buffer
	if err := testutil.EncodeQwen35GGUF(&fixture); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&fixture)
	if err != nil {
		panic(err)
	}
	model, err := nlp.QuantModelFromGGUF(&gguf.RawFileHandle{RawFile: raw})
	if err != nil {
		panic(err)
	}
	defer model.Close()
	fmt.Printf("%T\n", model)
	// Output: *nlp.QuantQwen35
}
