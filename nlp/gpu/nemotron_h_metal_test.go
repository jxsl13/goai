//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type nemotronLogitCapture struct {
	rows [][]float64
	next int
}

func (s *nemotronLogitCapture) Sample(logits []float64) int {
	s.rows = append(s.rows, slices.Clone(logits))
	return s.next
}

func (s *nemotronLogitCapture) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func TestMappedNemotronHMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Run("dense", func(t *testing.T) { checkMappedNemotronH(t, testutil.DenseNemotronHFixture(t)) })
	t.Run("moe", func(t *testing.T) { checkMappedNemotronH(t, testutil.NemotronHFixture(t)) })
}

func checkMappedNemotronH(t *testing.T, raw *gguf.RawFileHandle) {
	t.Helper()
	cpu, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	d, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.dk != 64 || d.kvStorage != kvF16 || d.table != nil || d.mappedEmbed.Shape == nil || d.eager == nil {
		t.Fatal("Nemotron-H did not use the mapped hybrid Metal decoder")
	}
	prompt := []int{1, 3, 8, 7, 11, 23, 16, 5, 6, 9}
	capture := &nemotronLogitCapture{next: 25}
	if _, err := cpu.Generate(prompt, 2, capture); err != nil {
		t.Fatal(err)
	}
	if _, err := d.StepNLast(prompt[:4], 0); err != nil {
		t.Fatal(err)
	}
	prefill, err := d.StepNLast(prompt[4:], 4)
	if err != nil {
		t.Fatal(err)
	}
	decode, err := d.Step(capture.next, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	restart, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range [][]float32{prefill, decode, restart} {
		for j, want := range capture.rows[i%2] {
			if delta := math.Abs(float64(got[j]) - want); !(delta < 0.006*max(1, math.Abs(want))) {
				t.Fatalf("stage %d logit %d: Metal=%g CPU=%g", i, j, got[j], want)
			}
		}
	}
}

// Use NVIDIA's Q4_K_M release pinned in docs/nvidia-models.md.
// CPU greedy IDs were checked against llama.cpp completion text.
func TestNemotronNano4BMetal(t *testing.T) {
	path := os.Getenv("GOAI_TEST_NEMOTRON_NANO_4B")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and GOAI_TEST_NEMOTRON_NANO_4B")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tpl, err := nlp.ChatTemplateFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	if tpl.Family() != "nemotron-h" || !tpl.SupportsThinking() {
		t.Fatal("missing Nano thinking template")
	}
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewMetalFromGGUF(raw, 2048)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	for _, tc := range []struct {
		text         string
		prompt, want []int
	}{
		{"The capital of France is", []int{1784, 8961, 1307, 5498, 1395}, []int{6993, 2613, 5646, 1681, 2925, 1338, 3890, 2878}},
		{"The first five prime numbers are", []int{1784, 2158, 6184, 8156, 8091, 1584}, []int{1032, 1050, 1044, 1032, 1051, 1044, 1032, 1053}},
		{"Water freezes at", []int{49576, 5370, 20199, 1513}, []int{1032, 1048, 12801, 1044, 1878, 1693, 1353, 1534}},
		{"A triangle has", []int{1065, 34216, 1934}, []int{3300, 15819, 1044, 1878, 1729, 2534, 1317, 3369}},
		{"Once upon a time", []int{23322, 6610, 1261, 2142}, []int{1044, 2156, 1486, 1261, 4945, 8401, 8876, 52206}},
	} {
		if ids := tok.Encode(tc.text); !slices.Equal(ids, tc.prompt) {
			t.Fatalf("%q encoded as %v", tc.text, ids)
		}
		out, err := d.Generate(tc.prompt, len(tc.want), nlp.Greedy())
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out, append(slices.Clone(tc.prompt), tc.want...)) {
			t.Errorf("%q generated %v", tc.text, out)
		}
	}
}
