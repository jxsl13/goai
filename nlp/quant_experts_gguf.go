package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

var expertWeightNames = [...]string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}

// A GGUF stack stores independent [out, in] matrices consecutively.
type quantizedMatrices struct {
	data                 []byte
	in, out, matrixBytes int
	qt                   gguf.QuantType
}

func splitQuantizedMatrices(q gguf.QuantTensor) (quantizedMatrices, error) {
	if len(q.Shape) != 3 || q.Shape[0] < 0 || q.Shape[1] <= 0 || q.Shape[0] > math.MaxInt/q.Shape[1] {
		return quantizedMatrices{}, fmt.Errorf("invalid matrix stack shape %v", q.Shape)
	}
	count, out, in := q.Shape[0], q.Shape[1], q.Shape[2]
	// Validate the full encoded length and block alignment without decoding.
	rows := q
	rows.Shape = tensor.Shape{count * out, in}
	if err := rows.GatherRowsF32(nil, nil); err != nil {
		return quantizedMatrices{}, err
	}
	stack := quantizedMatrices{data: q.Data, in: in, out: out, qt: gguf.QuantType(q.GGType)}
	if count > 0 {
		stack.matrixBytes = len(q.Data) / count
	}
	return stack, nil
}

func (s quantizedMatrices) linear(i int) *nn.QuantLinear {
	src := s.data[i*s.matrixBytes:][:s.matrixBytes]
	weight := make([]byte, len(src))
	copy(weight, src)
	return &nn.QuantLinear{Weight: weight, QT: s.qt, In: s.in, Out: s.out}
}

func loadFusedExperts(prefix string, inputs [3]gguf.QuantTensor, dim, hidden int) ([]*nn.QuantSwiGLU, error) {
	var banks [3]quantizedMatrices
	for i, q := range inputs {
		bank, err := splitQuantizedMatrices(q)
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s%s: %w", prefix, expertWeightNames[i], err)
		}
		in, out := dim, hidden
		if i == 2 {
			in, out = hidden, dim
		}
		if bank.in != in || bank.out != out {
			return nil, fmt.Errorf("nlp: GGUF %s%s has matrix shape [%d %d], want [%d %d]", prefix, expertWeightNames[i], bank.out, bank.in, out, in)
		}
		if q.Shape[0] != inputs[0].Shape[0] {
			return nil, fmt.Errorf("nlp: GGUF %s%s has %d experts, want %d", prefix, expertWeightNames[i], q.Shape[0], inputs[0].Shape[0])
		}
		banks[i] = bank
	}
	count := inputs[0].Shape[0]
	if count == 0 {
		return nil, nil
	}
	experts := make([]*nn.QuantSwiGLU, count)
	// Partition whole experts. Each projection owns its bytes even if a
	// caller keeps just one weight after releasing the rest of the model.
	const chunkBytes = 8 << 20
	largest := max(banks[0].matrixBytes, banks[1].matrixBytes, banks[2].matrixBytes)
	perChunk := 1 + (chunkBytes-1)/largest
	chunks := 1 + (count-1)/perChunk
	parallel.Rows(chunks, func(lo, hi int) {
		for i, end := lo*perChunk, min(hi*perChunk, count); i < end; i++ {
			experts[i] = &nn.QuantSwiGLU{
				Gate: banks[0].linear(i),
				Up:   banks[1].linear(i),
				Down: banks[2].linear(i),
			}
		}
	})
	return experts, nil
}
