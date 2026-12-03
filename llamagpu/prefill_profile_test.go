//go:build darwin && cgo

package llamagpu

import (
	"encoding/csv"
	"maps"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestTinyLlamaPrefillEncoderProfile records GPU timestamps separately from
// the uninstrumented timings in TestTinyLlamaVsLlamaCpp.
func TestTinyLlamaPrefillEncoderProfile(t *testing.T) {
	path := os.Getenv("GOAI_PREFILL_PROFILE_CSV")
	if path == "" {
		t.Skip("set GOAI_PREFILL_PROFILE_CSV to record encoder timings")
	}
	raw, err := gguf.OpenRaw(os.Getenv("GOAI_TINYLLAMA_GGUF"))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	d, err := NewQuantF16KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	rows := [][]string{{"queries", "prefix_tokens", "repeat", "encoder", "count", "gpu_stage_ns", "command_buffer_ns", "omitted_mps"}}
	for _, s := range [][2]int{{32, 0}, {64, 0}, {32, 128}, {32, 1536}} {
		n, prefix := s[0], s[1]
		input := make([]int, prefix+n)
		for i := range input {
			input[i] = 1 + i%2000
		}
		if prefix > 0 {
			if _, err := d.StepNLast(input[:prefix], 0); err != nil {
				t.Fatal(err)
			}
		}
		want, err := d.StepNLast(input[prefix:], prefix)
		if err != nil {
			t.Fatal(err)
		}
		for repeat := 1; repeat <= 5; repeat++ {
			profile := profilePrefill(t, d, input[prefix:], prefix, want)
			counts := map[string]int{}
			times := map[string]time.Duration{}
			for _, event := range profile.Events {
				counts[event.Label]++
				times[event.Label] += event.Duration
			}
			for _, name := range slices.Sorted(maps.Keys(counts)) {
				rows = append(rows, []string{strconv.Itoa(n), strconv.Itoa(prefix), strconv.Itoa(repeat), name, strconv.Itoa(counts[name]), strconv.FormatInt(times[name].Nanoseconds(), 10), strconv.FormatInt(profile.CommandDuration.Nanoseconds(), 10), strconv.Itoa(profile.OmittedMPS)})
			}
		}
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := csv.NewWriter(f).WriteAll(rows)
	closeErr := f.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
}

func profilePrefill(t *testing.T, d *Decoder, input []int, pos int, want []float32) metal.RecorderProfile {
	t.Helper()
	var profile metal.RecorderProfile
	original := d.ops.newRecorder
	defer func() { d.ops.newRecorder = original }()
	d.ops.newRecorder = func() (recorder, error) {
		r, err := metal.NewProfilingRecorder(2048)
		if err != nil {
			return nil, err
		}
		return mProfileRec{mRec{r}, &profile}, nil
	}
	got, err := d.StepNLast(input, pos)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) || profile.OmittedUnsupported != 0 || profile.OmittedOverflow != 0 {
		t.Fatalf("invalid prefill profile for %d tokens at %d: unsupported=%d overflow=%d", len(input), pos, profile.OmittedUnsupported, profile.OmittedOverflow)
	}
	return profile
}
