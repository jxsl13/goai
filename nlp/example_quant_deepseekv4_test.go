package nlp_test

import (
	"bytes"
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func openDeepSeekV4Example() *nlp.QuantDeepSeekV4 {
	var buf bytes.Buffer
	if err := testutil.EncodeDeepSeekV4GGUF(&buf, true); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&buf)
	if err != nil {
		panic(err)
	}
	m, err := nlp.QuantDeepSeekV4FromGGUF(&gguf.RawFileHandle{RawFile: raw})
	if err != nil {
		panic(err)
	}
	return m
}

// Greedy decoding from a small synthetic DeepSeek-V4 checkpoint.
func ExampleQuantDeepSeekV4() {
	m := openDeepSeekV4Example()
	defer m.Close()
	out, err := m.Generate([]int{1, 2, 3}, 4, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Println(len(out), m.Config.Ratios)
	// Output: 7 [0 4 128 4 0]
}

// A layer keeps the keys of its window and one key per complete block.
func ExampleQuantDeepSeekV4_DecodeStep() {
	m := openDeepSeekV4Example()
	defer m.Close()
	ctx := nlp.NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	for token := range 40 {
		if _, err := m.DecodeStep(ctx, st, token); err != nil {
			panic(err)
		}
	}
	window, blocks := st.CachedKeys(m, 1)
	fmt.Println(st.Len(), window, blocks)
	// Output: 40 15 10
}

// An in-memory checkpoint has no mapped pages, so it stays on the CPU.
func ExampleQuantDeepSeekV4_MapExperts() {
	m := openDeepSeekV4Example()
	defer m.Close()
	device, _ := backend.Get(backend.Metal)
	layers, err := m.MapExperts(device)
	fmt.Println(layers, err)
	// Output: 0 <nil>
}

// An in-memory checkpoint has no mapped Q8_0 matrices.
func ExampleQuantDeepSeekV4_MapAttention() {
	m := openDeepSeekV4Example()
	defer m.Close()
	device, _ := backend.Get(backend.Metal)
	matrices, err := m.MapAttention(device)
	fmt.Println(matrices, err)
	// Output: 0 <nil>
}
