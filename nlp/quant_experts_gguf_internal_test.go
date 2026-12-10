package nlp

import (
	"bytes"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestLoadFusedExperts(t *testing.T) {
	const count = 5
	banks := [3]gguf.QuantTensor{
		{GGType: uint32(gguf.Q8_0), Shape: tensor.Shape{count, 64, 32}, Data: make([]byte, count*64*34)},
		{GGType: uint32(gguf.Q4_0), Shape: tensor.Shape{count, 64, 32}, Data: make([]byte, count*64*18)},
		{GGType: uint32(gguf.BF16), Shape: tensor.Shape{count, 32, 64}, Data: make([]byte, count*32*64*2)},
	}
	var saved [3][]byte
	for j, b := range banks {
		for i := range b.Data {
			b.Data[i] = byte(i*7 + j*13 + i/251)
		}
		saved[j] = bytes.Clone(b.Data)
	}
	experts, err := loadFusedExperts("blk.0.", banks, 32, 64, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(experts) != count {
		t.Fatalf("got %d experts, want %d", len(experts), count)
	}
	for _, b := range banks {
		clear(b.Data)
	}
	for i, expert := range experts {
		for j, q := range []*nn.QuantLinear{expert.Gate, expert.Up, expert.Down} {
			b := banks[j]
			size := len(saved[j]) / count
			if q.QT != gguf.QuantType(b.GGType) || q.In != b.Shape[2] || q.Out != b.Shape[1] ||
				len(q.Weight) != cap(q.Weight) || !bytes.Equal(q.Weight, saved[j][i*size:(i+1)*size]) {
				t.Fatalf("expert %d projection %d differs from its GGUF matrix", i, j)
			}
			clear(q.Weight)
		}
	}
	for _, shape := range []tensor.Shape{{count}, {count, 0, 64}, {count, 32, 31}, {count, 32, 64}, {count, math.MaxInt, 64}} {
		bad := banks
		bad[1].Shape = shape
		if _, err := loadFusedExperts("blk.0.", bad, 32, 64, false); err == nil {
			t.Fatalf("accepted malformed expert shape %v", shape)
		}
	}
	// Removing one byte from every quantization block keeps the length
	// divisible by the number of blocks but breaks the Q8_0 encoding.
	banks[0].Data = banks[0].Data[:count*64*33]
	if _, err := loadFusedExperts("blk.0.", banks, 32, 64, false); err == nil {
		t.Fatal("accepted a truncated Q8_0 bank")
	}
}

func TestLoadFusedExpertsAcrossChunks(t *testing.T) {
	// Seventeen half-MiB matrices span two copy chunks. All three source
	// projections share the same bytes, but every loaded weight is mutable.
	const count, width = 17, 512
	const size = 2 * width * width
	q := gguf.QuantTensor{GGType: uint32(gguf.BF16), Shape: tensor.Shape{count, width, width}, Data: make([]byte, count*size)}
	for i := range count {
		q.Data[(i+1)*size-1] = byte(i + 1)
	}
	experts, err := loadFusedExperts("blk.0.", [3]gguf.QuantTensor{q, q, q}, width, width, false)
	if err != nil {
		t.Fatal(err)
	}
	for i, expert := range experts {
		if expert == nil {
			t.Fatalf("missing expert %d", i)
		}
		for _, proj := range []*nn.QuantLinear{expert.Gate, expert.Up, expert.Down} {
			if proj.Weight[size-1] != byte(i+1) {
				t.Fatalf("expert %d has incorrect or shared weight data", i)
			}
			proj.Weight[size-1] = 0
		}
		if q.Data[(i+1)*size-1] != byte(i+1) {
			t.Fatalf("expert %d modified the source", i)
		}
	}
}
