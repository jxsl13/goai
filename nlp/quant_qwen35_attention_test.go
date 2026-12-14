package nlp

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQwen35DecodeAttentionHeadParity(t *testing.T) {
	if parallel.Workers() < 2 {
		t.Skip("requires two CPU workers")
	}

	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()

	procs := runtime.GOMAXPROCS(0)
	t.Cleanup(func() { runtime.GOMAXPROCS(procs) })
	ctx := NewQuantProjectionContext(model.Out)
	const prefix = 128
	decode := func(workers int) ([]float32, int) {
		t.Helper()
		runtime.GOMAXPROCS(workers)
		st := model.NewDecodeState()
		st.pos = prefix
		for layer, weights := range model.Layers {
			if weights.Attn == nil {
				continue
			}
			size := prefix * model.Config.KVHeads * model.Config.HeadDim
			st.k[layer], st.v[layer] = make([]float32, size), make([]float32, size)
			for i := range size {
				st.k[layer][i] = float32(i%43-21) / 32
				st.v[layer][i] = float32(i%59-29) / 64
			}
		}
		logits, err := model.DecodeStep(ctx, st, 3)
		if err != nil {
			t.Fatal(err)
		}
		return logits, len(st.work.scores) / (prefix + 1)
	}

	want, serial := decode(1)
	got, concurrent := decode(2)
	if serial != 1 || concurrent != 2 {
		t.Fatalf("score buffers: serial %d, parallel %d; want 1 and 2", serial, concurrent)
	}
	for i, logit := range want {
		if math.Float32bits(got[i]) != math.Float32bits(logit) {
			t.Fatalf("logit %d: parallel %g, serial %g", i, got[i], logit)
		}
	}
}
