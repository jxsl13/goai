package nlp_test

import (
	"bytes"
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// Greedy decoding from a small synthetic Qwen3.5 checkpoint.
func ExampleQuantQwen35() {
	var buf bytes.Buffer
	if err := testutil.EncodeQwen35GGUF(&buf); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(bytes.NewReader(buf.Bytes()))
	if err != nil {
		panic(err)
	}
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		panic(err)
	}
	defer m.Close()
	out, err := m.Generate([]int{1, 2, 3}, 4, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Println(len(out), m.Config.Recurrent)
	// Output: 7 [true true true false]
}

// Step-by-step decoding with an explicit state.
func ExampleQuantQwen35_DecodeStep() {
	var buf bytes.Buffer
	if err := testutil.EncodeQwen35GGUF(&buf); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(bytes.NewReader(buf.Bytes()))
	if err != nil {
		panic(err)
	}
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		panic(err)
	}
	defer m.Close()
	ctx := nlp.NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	var logits []float32
	for _, token := range []int{1, 2, 3} {
		if logits, err = m.DecodeStep(ctx, st, token); err != nil {
			panic(err)
		}
	}
	fmt.Println(st.Len(), len(logits))
	// Output: 3 64
}

// Inspect an embedded draft block and enable it for greedy decoding.
func ExampleQwen35MTP() {
	var buf bytes.Buffer
	if err := testutil.EncodeQwen35GGUF(&buf); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(bytes.NewReader(buf.Bytes()))
	if err != nil {
		panic(err)
	}
	f := testutil.Qwen35Fixture
	if err := testutil.AppendQwen35Draft(raw, f.Layers, f.Dim); err != nil {
		panic(err)
	}
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		panic(err)
	}
	defer m.Close()
	draft, err := m.MTP()
	if err != nil {
		panic(err)
	}
	out, err := m.Generate([]int{1, 2, 3}, 4, nlp.Greedy(), nlp.WithMTP())
	if err != nil {
		panic(err)
	}
	fmt.Println(draft.Decoder.Config.Layers, len(out))
	// Output: 1 7
}
