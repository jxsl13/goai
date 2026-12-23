package nlp_test

import (
	"bytes"
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func openQwen4Example() (*nlp.QuantQwen4, func()) {
	var buf bytes.Buffer
	if err := testutil.EncodeQwen4GGUF(&buf); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(bytes.NewReader(buf.Bytes()))
	if err != nil {
		panic(err)
	}
	m, err := nlp.QuantQwen4FromGGUF(&gguf.RawFileHandle{RawFile: raw})
	if err != nil {
		panic(err)
	}
	return m, func() { _ = m.Close() }
}

// Greedy decoding from a small synthetic Qwen4 checkpoint.
func ExampleQuantQwen4() {
	m, done := openQwen4Example()
	defer done()
	out, err := m.Generate([]int{1, 2, 3}, 4, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Println(len(out), m.Config.Streams, m.Config.IndexBudget)
	// Output: 7 4 16
}

// Decode token by token and see how many n-gram rows were read.
func ExampleQuantQwen4_DecodeStep() {
	m, done := openQwen4Example()
	defer done()
	ctx := nlp.NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	for _, token := range []int{1, 2, 3} {
		if _, err := m.DecodeStep(ctx, st, token); err != nil {
			panic(err)
		}
	}
	fmt.Println(st.Len(), st.RowReads().Rows)
	// Output: 3 6
}

// Read the rows of a whole prompt at once. Repeated rows are read once.
func ExampleQwen4NGramEmbedding_LookupTokens() {
	m, done := openQwen4Example()
	defer done()
	tokens := []int32{5, 6, 5, 6, 5, 6}
	dst := make([]float32, len(tokens)*m.NGrams.Width())
	rows, err := m.NGrams.LookupTokens(dst, tokens, nil, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(rows, "of", len(tokens)*m.NGrams.Heads())
	// Output: 7 of 12
}

// Read the n-gram embeddings from the checkpoint and use the layers that
// Qwen4 shares with Qwen3.5 to size a decoder.
func ExampleQuantQwen4_ReadNGrams() {
	m, done := openQwen4Example()
	defer done()
	tokens := []int32{5, 6, 5}
	dst := make([]float32, len(tokens)*m.NGrams.Width())
	rows, err := m.ReadNGrams(dst, tokens, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(rows, len(m.Hybrid().Layers) == len(m.Layers))
	// Output: 6 true
}
