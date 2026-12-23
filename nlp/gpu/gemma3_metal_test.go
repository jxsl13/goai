//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

func TestGemma3MetalRealGGUF(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	path := os.Getenv("GOAI_TEST_GEMMA3_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_GEMMA3_GGUF to the pinned Q4_K_M checkpoint")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	cpuModel, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer cpuModel.Close()
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ref, err := cpuModel.(interface {
		OpenEagerDecode(*backend.Context, int) (*generation.EagerDecode, error)
	}).OpenEagerDecode(backend.NewContext().WithBackend(cpu), 544)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	d, err := NewMetalFromGGUF(raw, 544)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.dk != 256 || d.qDim != 1024 || d.d != 1152 {
		t.Fatalf("unexpected Gemma 3 widths head=%d query=%d residual=%d", d.dk, d.qDim, d.d)
	}
	if d.scale != 1.0/16 {
		t.Fatalf("Gemma 3 attention scale = %g, want %g", d.scale, 1.0/16)
	}
	for i, b := range d.blocks {
		want := 512
		if (i+1)%6 == 0 {
			want = 0
		}
		if b.attentionWindow != want || b.rotaryInverse == nil {
			t.Fatalf("layer %d window %d: want %d with rotary frequencies", i, b.attentionWindow, want)
		}
	}
	prompt := make([]int, 515)
	for i := range prompt {
		prompt[i] = 15 + (i*971)%4096
	}
	want := make([]float32, ref.Vocab)
	pos := 0
	for _, span := range []int{9, 250, 254, 1, 1, 9} {
		var got []float32
		if pos >= len(prompt) {
			break
		}
		chunk := prompt[pos:min(pos+span, len(prompt))]
		if len(chunk) == 1 && pos > 0 {
			got, err = d.Step(chunk[0], pos)
		} else {
			got, err = d.StepNLast(chunk, pos)
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := ref.Step(chunk, pos, true, false, want); err != nil {
			t.Fatal(err)
		}
		var dot, gg, ww float64
		for i, v := range want {
			g, w := float64(got[i]), float64(v)
			dot += g * w
			gg += g * g
			ww += w * w
		}
		cosine := dot / math.Sqrt(gg*ww)
		if !(cosine >= 0.99999) {
			t.Fatalf("pos=%d span=%d cosine=%g", pos, len(chunk), cosine)
		}
		pos += len(chunk)
	}
}

func TestGemma3MetalBatchWindow(t *testing.T) {
	path := os.Getenv("GOAI_TEST_GEMMA3_GGUF")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and GOAI_TEST_GEMMA3_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const streams, ctxSize, steps = 4, 640, 3
	lengths := [streams]int{31, 63, 511, 544}
	prompts := make([][]int32, streams)
	tokens := make([][steps]int32, streams)
	var reference [streams][steps][]float32
	solo, err := NewMetalFromGGUF(raw, ctxSize)
	if err != nil {
		t.Fatal(err)
	}
	defer solo.Release()
	for row, count := range lengths {
		input := make([]int, count)
		prompts[row] = make([]int32, count)
		for i := range input {
			input[i] = 15 + (i*971+row*119)%4096
			prompts[row][i] = int32(input[i])
		}
		if _, err := solo.StepNLast(input, 0); err != nil {
			t.Fatal(err)
		}
		for step := range steps {
			token := int32(32 + row*53 + step)
			tokens[row][step] = token
			logits, err := solo.Step(int(token), count+step)
			if err != nil {
				t.Fatal(err)
			}
			reference[row][step] = logits
		}
	}
	for _, spec := range []struct {
		name string
		pool int64
	}{{"contiguous", 0}, {"paged", 96 << 20}} {
		t.Run(spec.name, func(t *testing.T) {
			if spec.pool > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				t.Skip("paged attention requires Metal tier-2 argument buffers")
			}
			batch, err := NewBatchedMetalFromGGUF(raw, streams, ctxSize, WithMetalKVPoolBytes(spec.pool))
			if err != nil {
				t.Fatal(err)
			}
			defer batch.Close()
			active := make([]gpudecode.BatchSequence, streams)
			for i := range active {
				active[i] = batch.NewSequence()
				if active[i] == nil {
					t.Fatalf("no batch slot %d", i)
				}
				defer active[i].Release()
			}
			if _, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts); err != nil {
				t.Fatal(err)
			}
			for step := range steps {
				ids := make([]int32, streams)
				for i := range ids {
					ids[i] = tokens[i][step]
				}
				result, err := batch.Logits(active, ids)
				if err != nil {
					t.Fatal(err)
				}
				stride := result.Cols()
				got := make([]float32, streams*stride)
				err = result.DownloadF32(got)
				result.Free()
				if err != nil {
					t.Fatal(err)
				}
				for row := range streams {
					want, actual := reference[row][step], got[row*stride:][:stride]
					var dot, gg, ww float64
					for i, v := range want {
						g, w := float64(actual[i]), float64(v)
						dot += g * w
						gg += g * g
						ww += w * w
					}
					cosine := dot / math.Sqrt(gg*ww)
					if !(cosine >= .99999) || sampling.Argmax(actual) != sampling.Argmax(want) {
						t.Fatalf("row=%d position=%d cosine=%g: batch token %d, single %d",
							row, lengths[row]+step, cosine, sampling.Argmax(actual), sampling.Argmax(want))
					}
				}
			}
		})
	}
}

func BenchmarkGemma3MetalBatchWindow(b *testing.B) {
	path := os.Getenv("GOAI_TEST_GEMMA3_GGUF")
	if path == "" || !metal.Available() {
		b.Skip("requires Metal and GOAI_TEST_GEMMA3_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	const promptRows, decodeRows, ctxSize = 512, 128, 640
	for _, config := range []struct {
		name  string
		slots int
		bytes int64
	}{{"single", 1, 0}, {"contiguous4", 4, 0}, {"paged4", 4, 96 << 20}} {
		b.Run(config.name, func(b *testing.B) {
			if config.bytes > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				b.Skip("paged attention requires Metal tier-2 argument buffers")
			}
			dec, err := NewBatchedMetalFromGGUF(raw, config.slots, ctxSize, WithMetalKVPoolBytes(config.bytes))
			if err != nil {
				b.Fatal(err)
			}
			defer dec.Close()
			prefiller := dec.(gpudecode.BatchedLlamaPrefiller)
			prompts := make([][]int32, config.slots)
			for slot := range prompts {
				prompts[slot] = make([]int32, promptRows)
				for i := range prompts[slot] {
					prompts[slot][i] = int32(15 + (i*971+slot*123)%4096)
				}
			}
			active := make([]gpudecode.BatchSequence, config.slots)
			var prefillSeconds, decodeSeconds float64
			for b.Loop() {
				for i := range active {
					active[i] = dec.NewSequence()
					if active[i] == nil {
						b.Fatalf("no batch slot %d", i)
					}
				}
				start := time.Now()
				next, err := prefiller.Prefill(active, prompts)
				prefillSeconds += time.Since(start).Seconds()
				if err != nil {
					b.Fatal(err)
				}
				start = time.Now()
				for range decodeRows {
					next, err = dec.Decode(active, next)
					if err != nil {
						b.Fatal(err)
					}
				}
				decodeSeconds += time.Since(start).Seconds()
				for _, seq := range active {
					seq.Release()
				}
			}
			b.ReportMetric(0, "ns/op")
			b.ReportMetric(float64(config.slots*promptRows*b.N)/prefillSeconds, "pp512_tok/s")
			b.ReportMetric(float64(config.slots*decodeRows*b.N)/decodeSeconds, "tg128_tok/s")
		})
	}
}
