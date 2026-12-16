package gpu_test

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/audio"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// The reference IDs are captured at common_sampler_sample in llama-mtmd-cli
// b13375, using JFK and the two GGUFs pinned in audio/README.md.
func TestQwen3ASRCheckpoint(t *testing.T) {
	model, projector, wav := os.Getenv("GOAI_ASR_MODEL"), os.Getenv("GOAI_ASR_PROJECTOR"), os.Getenv("GOAI_ASR_WAV")
	if model == "" || projector == "" || wav == "" {
		t.Skip("set GOAI_ASR_MODEL, GOAI_ASR_PROJECTOR and GOAI_ASR_WAV")
	}
	data, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	samples, err := audio.DecodeWAV(data)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(model)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	prefix := []int{151644, 872, 198, 151669}
	suffix := []int{151670, 151645, 198, 151644, 77091, 198}
	want := []int{11528, 6364, 151704, 3036, 773, 11, 847, 12357, 8877, 11, 2548, 537, 1128, 697, 3146, 646, 653, 369, 498, 26, 2548, 1128, 498, 646, 653, 369, 697, 3146, 13, 151645}
	for _, name := range []backend.Name{backend.CPU, backend.Metal, backend.Vulkan} {
		t.Run(string(name), func(t *testing.T) {
			be, ok := backend.Get(name)
			if !ok {
				t.Skip("backend unavailable")
			}
			p, err := audio.OpenQwen3Projector(projector)
			if err != nil {
				t.Fatal(err)
			}
			defer p.Close()
			start := time.Now()
			rows, err := p.Project(backend.NewContext().WithBackend(be), samples)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal([]int(rows.Shape()), []int{143, 1024}) {
				t.Fatal(rows.Shape())
			}
			t.Log("projection", time.Since(start))
			var got []int
			if name == backend.CPU {
				q, e := nlp.QuantDenseFromMappedGGUF(raw)
				if e != nil {
					t.Fatal(e)
				}
				defer q.Close()
				start = time.Now()
				got, err = q.GenerateWithEmbeddings(prefix, suffix, rows, 80, nlp.Greedy(), nlp.WithBackend(be), nlp.WithEOS(151645))
			} else {
				var d *gpu.Decoder
				if name == backend.Metal {
					d, err = gpu.NewMetalFromGGUF(raw, 2048)
				} else {
					d, err = gpu.NewVulkanFromGGUF(raw, 2048)
				}
				if err != nil {
					t.Fatal(err)
				}
				defer d.Release()
				start = time.Now()
				got, err = gpu.GenerateWithEmbeddings(d, prefix, suffix, rows, 80, nil, nlp.WithEOS(151645))
			}
			t.Log("generation", time.Since(start))
			if err != nil || !slices.Equal(got, want) {
				t.Fatalf("got %v, %v; want %v", got, err, want)
			}
		})
	}
}
