//go:build darwin && cgo

package gpu

import (
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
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

func TestNemotronHPromptCheckpoint(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, tc := range []struct {
		name string
		raw  *gguf.RawFileHandle
	}{
		{"dense", testutil.DenseNemotronHFixture(t)}, {"moe", testutil.NemotronHFixture(t)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			profile, err := ProfileGGUF(tc.raw)
			if err != nil {
				t.Fatal(err)
			}
			// One 32-channel state matrix and the active two rows of convolution history.
			const bytes = 4 * (32*128 + 2*(32+2*2*128))
			if profile.singleHistory != bytes {
				t.Fatalf("snapshot bytes %d, want %d", profile.singleHistory, bytes)
			}
			prompt := []int{1, 3, 8, 7, 11, 23, 16, 5, 6, 9, 13}
			for _, policy := range []struct {
				name  string
				limit int64
				max   int
				reuse bool
			}{
				{"exact", bytes, 1, true}, {"small", bytes - 1, 1, false}, {"disabled", 0, -1, false},
			} {
				t.Run(policy.name, func(t *testing.T) {
					dec, err := NewSingleMetalBatchDecoder(tc.raw, 64)
					if err != nil {
						t.Fatal(err)
					}
					sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, PrefillBatch: 4, MaxCheckpoints: policy.max, PromptCacheBytes: policy.limit})
					if err != nil {
						dec.Close()
						t.Fatal(err)
					}
					defer sch.Close()
					run := singlePromptProbe(t, sch)
					hit := 0
					if policy.reuse {
						hit = len(prompt) - 1
					}
					// Odd and even decode counts select opposite convolution buffers.
					run(prompt, 3, 0, true)
					got, a := run(prompt, 4, hit, true)
					branch := slices.Clone(prompt)
					branch[len(branch)-1] = 17
					changed, b := run(branch, 3, hit, true)
					cold, c := run(branch, 3, 0, false)
					if !slices.Equal(changed, cold) || !slices.Equal(b, c) || len(c) != 32 {
						t.Fatal("branch differs from fresh decode")
					}
					cold, c = run(prompt, 4, 0, false)
					if !slices.Equal(got, cold) || !slices.Equal(a, c) {
						t.Fatal("restored prompt differs from fresh decode")
					}
					run(prompt, 3, 0, true)
					branch[2] = 15
					run(branch, 2, 0, true)
					run(prompt, 2, 0, true)
				})
			}
		})
	}
}

func TestNemotronHCheckpointFailure(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	dec, err := NewSingleMetalBatchDecoder(testutil.DenseNemotronHFixture(t), 64)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	d := dec.(*singleDecoder)
	ids := []int{1, 2, 3, 4}
	seq := d.NewSequence().(*singleSequence)
	if err := d.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{{1, 2, 3}}); err != nil {
		t.Fatal(err)
	}
	acquire := d.dec.ops.newRecorder
	fail := func() (recorder, error) { return nil, errors.New("injected recorder failure") }
	d.dec.ops.newRecorder = fail
	seq.RememberPrompt(ids[:3])
	if d.mixerState != nil || len(d.prompt) != 0 {
		t.Fatal("failed copy published a checkpoint")
	}
	d.dec.ops.newRecorder = acquire
	seq.RememberPrompt(ids[:3])
	seq.Release()
	if d.queuePrefix(&scheduledBatchRequest{history: ids, reusePrompt: true}) != 3 {
		t.Fatal("missing queued checkpoint")
	}
	d.dec.ops.newRecorder = fail
	next := d.NewSequenceForPrompt(ids)
	d.dec.ops.newRecorder = acquire
	defer next.Release()
	if next.Len() != 0 || d.mixerState != nil || len(d.prompt) != 0 {
		t.Fatal("failed restore retained a prefix")
	}
	if _, err := d.Prefill([]gpudecode.BatchSequence{next}, [][]int32{{1, 2, 3, 4}}); err != nil {
		t.Fatal(err)
	}
}

func TestNemotronHBranchCheckpoint(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, raw := range []*gguf.RawFileHandle{testutil.DenseNemotronHFixture(t), testutil.NemotronHFixture(t)} {
		arch := raw.Metadata["general.architecture"].(string)
		raw.Metadata[arch+".context_length"] = uint32(640)
		for _, tc := range []struct {
			name   string
			limit  int
			reduce int64
			hit    int
		}{
			{"both", 2, 0, 513}, {"one", 1, 0, 0}, {"shortBudget", 2, 1, 0},
		} {
			t.Run(arch+"/"+tc.name, func(t *testing.T) {
				dec, err := NewSingleMetalBatchDecoder(raw, 640)
				if err != nil {
					t.Fatal(err)
				}
				size := dec.(*singleDecoder).dec.promptSnapshotBytes()
				profile, err := ProfileGGUF(raw)
				if err != nil || profile.singleHistory != 3*size {
					dec.Close()
					t.Fatalf("snapshot reserve %d for %d: %v", profile.singleHistory, size, err)
				}
				sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, PrefillBatch: 512, MaxCheckpoints: tc.limit, PromptCacheBytes: 2*size - tc.reduce})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				defer sch.Close()
				run := singlePromptProbe(t, sch)
				// The first row of the next chunk must retain prior convolution history.
				prompt := make([]int, 577)
				for i := range prompt {
					prompt[i] = (7*i + 11) % 32
				}
				run(prompt, 3, 0, true)
				run(prompt, 3, len(prompt)-1, true)
				edit := slices.Clone(prompt)
				edit[513] ^= 1
				warm, a := run(edit, 3, tc.hit, true)
				run(prompt, 3, tc.hit, true)
				// The changed final checkpoint must not survive the rewind.
				run(edit, 3, tc.hit, true)
				cold, b := run(edit, 3, 0, false)
				if len(a) != 32 || len(b) != len(a) || !slices.Equal(warm, cold) {
					t.Fatalf("warm %v cold %v", warm, cold)
				}
				for i, v := range a {
					if !(math.Abs(v-b[i]) < 0.006*max(1, math.Abs(b[i]))) {
						t.Fatalf("logit %d warm %g, cold %g", i, v, b[i])
					}
				}
				run(prompt, 3, 0, true)
				edit[512] ^= 1
				run(edit, 3, 0, true)
			})
		}
	}
}

func TestNemotronHPeriodicCheckpoints(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, raw := range []*gguf.RawFileHandle{testutil.DenseNemotronHFixture(t), testutil.NemotronHFixture(t)} {
		arch := raw.Metadata["general.architecture"].(string)
		raw.Metadata[arch+".context_length"] = uint32(2048)
		for _, tc := range []struct {
			name            string
			limit, interval int
			shortage        int64
			recent, older   int
		}{
			{"both", 0, 512, 0, 1536, 1024},
			{"one", 3, 512, 0, 1536, 0},
			{"short", 4, 512, 1, 1536, 0},
			{"suffix", 2, 512, 0, 0, 0},
			{"wider", 4, 1024, 0, 1024, 1024},
		} {
			t.Run(arch+"/"+tc.name, func(t *testing.T) {
				dec, err := NewSingleMetalBatchDecoder(raw, 2048)
				if err != nil {
					t.Fatal(err)
				}
				size := dec.(*singleDecoder).dec.promptSnapshotBytes()
				profile, err := ProfileGGUF(raw)
				if err != nil || profile.singleHistory != 4*size {
					dec.Close()
					t.Fatalf("checkpoint reserve %d for %d: %v", profile.singleHistory, size, err)
				}
				sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{
					ReusePrompt: true, TokenBudget: 2048, PrefillBatch: 2048,
					MaxCheckpoints: tc.limit, PromptCacheBytes: 4*size - tc.shortage, CheckpointInterval: tc.interval,
				})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				defer sch.Close()
				run := singlePromptProbe(t, sch)
				p := make([]int, 1792)
				for i := range p {
					p[i] = (i*7 + 3) % 32
				}
				run(p, 2, 0, true)
				run(p, 2, 1791, true)
				tail := slices.Clone(p)
				tail[1728] ^= 1
				run(tail, 2, 1728, true)
				recent := slices.Clone(p)
				recent[1536] ^= 2
				run(recent, 2, tc.recent, true)
				older := slices.Clone(p)
				older[1024] ^= 3
				warm, a := run(older, 2, tc.older, true)
				// The former 1536-token prefix was overwritten by the rewind.
				run(recent, 2, tc.older, true)
				cold, b := run(older, 2, 0, false)
				if !slices.Equal(warm, cold) || len(a) != 32 || len(a) != len(b) {
					t.Fatalf("warm %v cold %v", warm, cold)
				}
				for i, v := range a {
					if !(math.Abs(v-b[i]) < 0.006*max(1, math.Abs(b[i]))) {
						t.Fatalf("logit %d warm %g, cold %g", i, v, b[i])
					}
				}
				// No snapshot from the initial 512 rows may outlive eviction.
				run(p, 2, 0, true)
				p[512] ^= 1
				run(p, 2, 0, true)
			})
		}
	}
}
