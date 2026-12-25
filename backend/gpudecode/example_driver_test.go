package gpudecode_test

import (
	"encoding/binary"
	"fmt"

	_ "github.com/jxsl13/goai"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func checked[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

func smallModel() *nlp.Llama {
	return checked(nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 32, Ctx: 16, Dim: 256, Heads: 4, KVHeads: 2, Layers: 1,
		Hidden: 256, Eps: 1e-5, RopeBase: 10000,
	}, 42))
}

// An engine provider needs the original [input, output] matrices and host model
// configuration. Constructing this description does not copy the weights.
func modelWeights(m *nlp.Llama) gpudecode.LlamaWeights {
	c := m.Config
	w := gpudecode.LlamaWeights{
		Vocab: c.Vocab, Ctx: c.Ctx, Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads,
		Hidden: c.Hidden, Eps: c.Eps, RopeBase: c.RopeBase,
		TokEmb: m.TokEmb, Norm: m.Norm.Gamma, Out: m.Out,
	}
	for _, b := range m.Blocks {
		w.Blocks = append(w.Blocks, gpudecode.LlamaBlockWeights{
			AttnNorm: b.AttnNorm.Gamma, FFNNorm: b.FFNNorm.Gamma,
			Wq: b.Wq, Wk: b.Wk, Wv: b.Wv, Wo: b.Wo,
			Gate: b.FFN.Wgate, Up: b.FFN.Wup, Down: b.FFN.Wdown,
		})
	}
	return w
}

func ExampleLlamaWeights() {
	w := modelWeights(smallModel())
	queryAndKeyWidths := func(block gpudecode.LlamaBlockWeights) (int, int) {
		return block.Wq.Shape()[1], block.Wk.Shape()[1]
	}
	// The two key/value heads share attention across four query heads.
	fmt.Println(queryAndKeyWidths(w.Blocks[0]))
	// Output: 256 128
}

func ExampleBatchedLlama() {
	model := smallModel()
	provider, ok := decodeProvider[gpudecode.BatchedLlamaProvider]()
	tokens := []int32{3, 5}
	if !ok {
		// The portable model processes the two independent sequences separately.
		ctx := backend.NewContext().WithBackend(backend.Reference())
		for _, token := range tokens {
			logits := checked(model.Forward(ctx, []int{int(token)}))
			fmt.Println(logits.Shape()[1], "scores")
		}
		return
	}

	decoder := checked(provider.NewBatchedLlamaF16(modelWeights(model), len(tokens), model.Config.Ctx))
	defer decoder.Close()
	seqs := make([]gpudecode.BatchSequence, len(tokens))
	for i := range seqs {
		seqs[i] = decoder.NewSequence()
		defer seqs[i].Release()
	}
	read := func(logits gpudecode.BatchLogits) *tensor.Tensor {
		defer logits.Free()
		return checked(logits.ToHost())
	}
	host := read(checked(decoder.Logits(seqs, tokens)))
	for range host.Shape()[0] {
		fmt.Println(host.Shape()[1], "scores")
	}
	// Output:
	// 32 scores
	// 32 scores
}

func ExampleLlamaGraph() {
	model := smallModel()
	provider, ok := decodeProvider[gpudecode.LlamaGraphProvider]()
	if !ok {
		ctx := backend.NewContext().WithBackend(backend.Reference())
		logits := checked(model.Forward(ctx, []int{3}))
		fmt.Println(logits.Shape()[1], "scores")
		return
	}

	graph := checked(provider.NewQ4KLlamaGraph(modelWeights(model), model.Config.Ctx, false))
	defer graph.Release()
	if err := graph.Capture(); err != nil {
		panic(err)
	}
	if err := graph.Launch(3, 0); err != nil {
		panic(err)
	}
	// Take a copy before another replay overwrites the device logits.
	snapshot := func(logits gpudecode.GraphLogits) []float32 {
		values := make([]float32, model.Config.Vocab)
		if err := logits.DownloadF32(values); err != nil {
			panic(err)
		}
		return values
	}
	fmt.Println(len(snapshot(graph.DeviceLogits())), "scores")
	// Output: 32 scores
}

// Reuse one resident Q8 projection across two decode steps.
func ExampleWeight() {
	const width = 32 // one Q8_0 block
	ones := make([]float32, width)
	for i := range ones {
		ones[i] = 1
	}
	factory, ok := decodeProvider[gpudecode.RecorderFactory]()
	if !ok {
		for _, x := range []float32{1, 2} {
			var sum float32
			for _, w := range ones {
				sum += x * w
			}
			fmt.Printf("%.0f\n", sum)
		}
		return
	}

	var weight gpudecode.Weight
	if q, ok := factory.(gpudecode.CUDAFactory); ok {
		weight = checked(q.QuantizeDecodeQ8(tensor.FromFloat32(tensor.Shape{width, 1}, ones)))
	} else {
		// Checkpoint row: binary16 scale 1 followed by 32 int8 coefficients of 1.
		raw := make([]byte, 2+width)
		binary.LittleEndian.PutUint16(raw, 0x3c00)
		for i := range raw[2:] {
			raw[2+i] = 1
		}
		weight = checked(factory.UploadDecodeWeight(raw, uint32(gguf.Q8_0), 1, width))
	}
	defer weight.Close()
	in := checked(factory.NewDecodeBuffer(ones))
	defer in.Release()
	out := checked(factory.NewDecodeBuffer([]float32{0}))
	defer out.Release()

	record := factory.NewDecodeRecorder
	if m, ok := factory.(gpudecode.MetalFactory); ok {
		// Keep the recorder pool local to this sequence of serial steps.
		acquire := m.NewDecodeRecorderPool()
		record = func() (gpudecode.Recorder, error) { return acquire(false) }
	}
	step := func() float32 {
		r := checked(record())
		defer r.Free()
		if err := r.QMatMulResident(in, weight, out, 1); err != nil {
			panic(err)
		}
		if err := r.Finish(); err != nil {
			panic(err)
		}
		var y [1]float32
		if err := out.DownloadF32(y[:]); err != nil {
			panic(err)
		}
		return y[0]
	}
	fmt.Printf("%.0f\n", step())
	for i := range ones {
		ones[i] = 2
	}
	if err := in.UploadF32(ones); err != nil {
		panic(err)
	}
	fmt.Printf("%.0f\n", step())
	// Output:
	// 32
	// 64
}

func decodeProvider[T any]() (T, bool) {
	for _, name := range backend.Available() {
		driver, _ := backend.Get(name)
		if provider, ok := driver.(T); ok {
			return provider, true
		}
	}
	var zero T
	return zero, false
}

func ExampleQuantizedLlamaBlockWeights() {
	layer := checked(nlp.QuantizeLlama(smallModel(), gguf.Q4_K)).Blocks[0]
	q, k := layer.Wq, layer.Wk
	block := gpudecode.QuantizedLlamaBlockWeights{
		Wq: gguf.QuantTensor{Data: q.Weight, GGType: uint32(q.QT), Shape: tensor.Shape{q.Out, q.In}},
		Wk: gguf.QuantTensor{Data: k.Weight, GGType: uint32(k.QT), Shape: tensor.Shape{k.Out, k.In}},
	}
	fmt.Println(block.Wq.Shape, block.Wk.Shape)
	// Output: (256, 256) (128, 256)
}

func ExampleQuantizedLlamaWeights() {
	const vocabulary, width = 2, 4
	embedding := [vocabulary][width]float32{{1, 0, 0, 0}, {0, 1, 0, 0}}
	weights := gpudecode.QuantizedLlamaWeights{
		Vocab: vocabulary, Dim: width,
		GatherEmbedding: func(tokens []int32, dst []float32) error {
			for i, token := range tokens {
				copy(dst[i*width:][:width], embedding[token][:])
			}
			return nil
		},
	}
	dst := make([]float32, width)
	if err := weights.GatherEmbedding([]int32{1}, dst); err != nil {
		panic(err)
	}
	fmt.Println(dst)
	// Output: [0 1 0 0]
}

func ExampleBatchedQuantizedLlamaProvider() {
	// A caller can discover this optional interface on its configured backend.
	cpu, _ := backend.Get(backend.CPU)
	_, ok := cpu.(gpudecode.BatchedQuantizedLlamaProvider)
	fmt.Println("paged GPU decoding on CPU:", ok)
	// Output: paged GPU decoding on CPU: false
}
