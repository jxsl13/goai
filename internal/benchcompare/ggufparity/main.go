// Command ggufparity compares goai's public decoder on explicit token IDs
// with full vocabulary rows from testdata/bench_smollm2_llamacpp.cpp.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/tensor"
)

type policy struct {
	RequireTop bool    `json:"require_top"`
	MinCosine  float64 `json:"min_cosine"`
	MaxTV      float64 `json:"max_tv"`
}

type batchForwarder interface {
	Forward(*backend.Context, []int) (*tensor.Tensor, error)
}

type config struct {
	Context           int    `json:"requested_context,omitempty"`
	Qwen35PrefillRows int    `json:"qwen35_prefill_rows,omitempty"`
	Model             string `json:"model"`
	Inputs            string `json:"inputs"`
	Reference         string `json:"reference"`
	ReferenceLabel    string `json:"reference_label,omitempty"`
	Backend           string `json:"backend"`
	Mode              string `json:"requested_mode"`
	policy
}

type row struct {
	Position   int     `json:"position"`
	RefTop     int     `json:"ref_top"`
	GoTop      int     `json:"go_top"`
	RefMargin  float64 `json:"ref_margin"`
	Cosine     float64 `json:"cosine"`
	RelativeL2 float64 `json:"relative_l2"`
	MaxAbs     float64 `json:"max_abs"`
	TV         float64 `json:"tv"`
}

type trace struct {
	BoundaryAPI         string `json:"full_context_api,omitempty"`
	Case                int    `json:"case"`
	Mode                string `json:"mode"`
	ExpectedRows        int    `json:"expected_rows"`
	Rows                []row  `json:"rows"`
	FirstTopMismatch    *int   `json:"first_top_mismatch,omitempty"`
	FirstOutOfTolerance *int   `json:"first_out_of_tolerance,omitempty"`
	Error               string `json:"error,omitempty"`
}

type referenceDetails struct {
	Microbatch         int     `json:"microbatch,omitempty"`
	ContinuationTokens *int    `json:"continuation_tokens,omitempty"`
	Context            int     `json:"context,omitempty"`
	Model              string  `json:"model"`
	Inputs             [][]int `json:"inputs"`
	Vocab              int     `json:"vocab"`
	RequestedGPULayers int     `json:"requested_gpu_layers"`
	KVType             string  `json:"kv_type"`
	FlashAttention     string  `json:"flash_attention"`
}

type report struct {
	RegisteredBackends      []backend.Name    `json:"registered_backends"`
	DefaultBackend          backend.Name      `json:"default_backend"`
	Qwen35ProjectionBackend backend.Name      `json:"qwen35_projection_backend,omitempty"`
	DecoderContext          int               `json:"decoder_context,omitempty"`
	ReferenceDetails        *referenceDetails `json:"reference_details,omitempty"`
	config
	Architecture string   `json:"architecture"`
	Vocab        int      `json:"vocab"`
	Traces       []*trace `json:"traces"`
	Error        string   `json:"error,omitempty"`
	Passed       bool     `json:"passed"`
}

func main() {
	var c config
	var dest string
	flag.StringVar(&c.Model, "model", "", "GGUF checkpoint")
	flag.StringVar(&c.Inputs, "inputs", "", "JSON array of nonempty arrays of input token IDs")
	flag.StringVar(&c.Reference, "reference", "", "directory of case-N.f32 raw llama.cpp output files")
	flag.StringVar(&c.ReferenceLabel, "reference-label", "", "reference build/backend description for provenance")
	flag.IntVar(&c.Context, "context", 0, "effective reference context; new reference manifests supply it automatically")
	flag.IntVar(&c.Qwen35PrefillRows, "qwen35-prefill-rows", 0, "physical prefill width for the direct Qwen3.5-family Metal decoder (zero uses its default)")
	flag.StringVar(&c.Backend, "backend", string(backend.CPU), "goai backend: cpu, cpu-q8k or metal")
	flag.StringVar(&c.Mode, "mode", "all", "trace to compare: all, step, prefill, last, forward, or continuation")
	flag.StringVar(&dest, "report", "", "write JSON report to this path (default stdout)")
	flag.Float64Var(&c.MinCosine, "min-cos", 0.995, "minimum acceptable per-row cosine")
	flag.Float64Var(&c.MaxTV, "max-tv", 0.10, "maximum acceptable per-row total variation distance")
	flag.BoolVar(&c.RequireTop, "require-top", false, "also require the same highest-scoring token on every row")
	flag.Parse()
	r := report{config: c}
	if err := r.compare(); err != nil {
		r.Error = err.Error()
	}
	r.Passed = r.passes()
	data, err := json.MarshalIndent(r, "", "  ")
	if err == nil {
		data = append(data, '\n')
		if dest != "" {
			err = os.WriteFile(dest, data, 0644)
		} else {
			_, err = os.Stdout.Write(data)
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if !r.Passed {
		os.Exit(1)
	}
}

func (r *report) passes() bool {
	if r.Error != "" || len(r.Traces) == 0 {
		return false
	}
	for _, t := range r.Traces {
		if t.Error != "" || len(t.Rows) != t.ExpectedRows || t.FirstOutOfTolerance != nil ||
			r.RequireTop && t.FirstTopMismatch != nil {
			return false
		}
	}
	return true
}

func (r *report) compare() error {
	name := backend.Name(r.Backend)
	if r.Model == "" || r.Inputs == "" || r.Reference == "" || (name != backend.CPU && name != backend.CPUQ8K && name != backend.Metal) {
		return errors.New("provide -model, -inputs, -reference, and a cpu, cpu-q8k or metal backend")
	}
	if r.Context < 0 {
		return errors.New("context must be nonnegative")
	}
	if !slices.Contains([]string{"all", "step", "prefill", "last", "forward", "continuation"}, r.Mode) {
		return errors.New("invalid mode: use all, step, prefill, last, forward, or continuation")
	}
	if !(r.MinCosine >= -1 && r.MinCosine <= 1 && r.MaxTV >= 0 && r.MaxTV <= 1) {
		return errors.New("invalid acceptance thresholds")
	}
	input, err := os.ReadFile(r.Inputs)
	if err != nil {
		return err
	}
	var prompts [][]int
	if err = json.Unmarshal(input, &prompts); err != nil {
		return err
	}
	if len(prompts) == 0 {
		return errors.New("no prompts")
	}
	metadata, err := os.ReadFile(filepath.Join(r.Reference, "reference.json"))
	if err == nil {
		var ref referenceDetails
		if err := json.Unmarshal(metadata, &ref); err != nil {
			return fmt.Errorf("reference metadata: %w", err)
		}
		if ref.Vocab < 1 || !slices.EqualFunc(prompts, ref.Inputs, slices.Equal[[]int]) {
			return errors.New("reference metadata contains a different token sequence or invalid vocabulary")
		}
		r.ReferenceDetails = &ref
		r.Vocab = ref.Vocab
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	var held *int
	if ref := r.ReferenceDetails; ref != nil {
		held = ref.ContinuationTokens
	}
	if held != nil {
		if r.Mode != "all" && r.Mode != "continuation" {
			return errors.New("compact reference contains only the prompt-end and continuation rows")
		}
		for i, ids := range prompts {
			if *held < 0 || *held >= len(ids) {
				return fmt.Errorf("case %d: continuation_tokens %d must leave a nonempty prompt", i, *held)
			}
		}
	} else if r.Mode == "continuation" {
		return errors.New("continuation mode requires reference metadata with continuation_tokens")
	}
	if r.Qwen35PrefillRows < 0 || (r.Qwen35PrefillRows != 0 && name != backend.Metal) {
		return errors.New("qwen35-prefill-rows requires Metal and a nonnegative width")
	}
	raw, err := gguf.OpenRawModel(r.Model)
	if err != nil {
		return err
	}
	defer raw.Close()
	r.Architecture, _ = raw.Metadata["general.architecture"].(string)
	if vocab, ok := raw.Metadata["tokenizer.ggml.tokens"].([]any); ok {
		if r.Vocab > 0 && len(vocab) != r.Vocab {
			return fmt.Errorf("GGUF has %d vocabulary entries, reference has %d", len(vocab), r.Vocab)
		}
		r.Vocab = len(vocab)
	}
	longest := 0
	for i, ids := range prompts {
		if len(ids) == 0 || slices.Min(ids) < 0 {
			return fmt.Errorf("case %d: empty input or negative token ID", i)
		}
		longest = max(longest, len(ids))
	}
	contextLimit := r.Context
	if ref := r.ReferenceDetails; ref != nil && ref.Context > 0 {
		if contextLimit > 0 && contextLimit != ref.Context {
			return fmt.Errorf("requested context %d differs from reference %d", contextLimit, ref.Context)
		}
		contextLimit = ref.Context
	}
	if contextLimit > 0 && contextLimit < longest {
		return fmt.Errorf("context %d does not fit %d prompt tokens", contextLimit, longest)
	}
	r.RegisteredBackends = backend.Available()
	var cpu backend.Backend
	if name != backend.Metal {
		var ok bool
		cpu, ok = backend.Get(name)
		if !ok {
			return fmt.Errorf("requested backend %q is not registered", name)
		}
		defer backend.SetPreference(backend.Preference()...)
		backend.SetPreference(name)
	}
	r.DefaultBackend = backend.Default().Name()
	var d *gpu.Decoder
	var m nlp.QuantModel
	if name == backend.Metal {
		limit := max(contextLimit, longest)
		if r.Qwen35PrefillRows > 0 {
			if r.Architecture != "qwen35" && r.Architecture != "qwen35moe" {
				return fmt.Errorf("qwen35-prefill-rows is unavailable for %q", r.Architecture)
			}
			d, err = gpu.NewQuantQwen35MetalFromGGUF(raw, limit, gpu.WithQwen35PrefillChunkSize(r.Qwen35PrefillRows))
		} else {
			d, err = gpu.NewMetalFromGGUF(raw, limit)
		}
		if err != nil {
			return err
		}
		defer d.Release()
		r.DecoderContext = d.Ctx()
	} else {
		m, err = nlp.QuantModelFromGGUF(raw)
		if err != nil {
			return err
		}
		defer m.Close()
		switch quant := m.(type) {
		case *nlp.QuantLlama:
			if contextLimit > 0 {
				quant.Config.Ctx = contextLimit
			}
			r.DecoderContext = quant.Config.Ctx
		case *nlp.QuantQwen35:
			// This Generate implementation chooses its quantized projection
			// context independently of the caller's WithBackend option.
			r.Qwen35ProjectionBackend = nlp.NewQuantProjectionContext(quant.Out).Backend.Name()
		}
	}
	modes := []string{"step", "prefill"}
	if d != nil {
		modes = append(modes, "last")
	}
	if _, ok := m.(batchForwarder); ok {
		modes = append(modes, "forward")
	}
	if held != nil {
		modes = []string{"continuation"}
	} else if r.Mode != "all" {
		modes = []string{r.Mode}
	}
	for i, ids := range prompts {
		for _, mode := range modes {
			t := &trace{Case: i, Mode: mode, ExpectedRows: len(ids)}
			if held != nil {
				t.ExpectedRows = *held + 1
			} else if mode == "last" || (mode == "prefill" && m != nil) {
				t.ExpectedRows = 1
			}
			r.Traces = append(r.Traces, t)
			if err := r.checkCase(t, ids, d, m, cpu); err != nil {
				t.Error = err.Error()
			}
		}
	}
	return nil
}

func (r *report) checkCase(t *trace, ids []int, d *gpu.Decoder, m nlp.QuantModel, cpu backend.Backend) error {
	path := filepath.Join(r.Reference, fmt.Sprintf("case-%d.f32", t.Case))
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return err
	}
	referenceRows := len(ids)
	if t.Mode == "continuation" {
		referenceRows = *r.ReferenceDetails.ContinuationTokens + 1
	}
	first := len(ids) - referenceRows
	n := int64(referenceRows) * 4
	if stat.Size() == 0 || stat.Size()%n != 0 {
		return fmt.Errorf("reference has %d bytes for %d rows", stat.Size(), referenceRows)
	}
	vocab := int(stat.Size() / n)
	if r.Vocab != 0 && r.Vocab != vocab {
		return fmt.Errorf("reference vocabulary changed from %d to %d", r.Vocab, vocab)
	}
	r.Vocab = vocab
	if slices.Max(ids) >= vocab {
		return fmt.Errorf("input token outside reference vocabulary of %d", vocab)
	}
	check := rowCheck{f: f, first: first, vocab: vocab, policy: r.policy, t: t}
	// Generate reserves space for the sampled token, even though its final
	// input has valid logits. At full capacity score the inputs directly,
	// without increasing Ctx and potentially changing the RoPE profile.
	dense, isDense := m.(*nlp.QuantLlama)
	full := isDense && dense.Config.Ctx == len(ids)
	if full && (t.Mode == "step" || t.Mode == "continuation") {
		t.BoundaryAPI = "DecodeStep"
		ctx, cache := backend.NewContext().WithBackend(cpu), dense.NewCache()
		for pos, id := range ids {
			logits, err := dense.DecodeStep(ctx, cache, id, pos)
			if err != nil {
				return fmt.Errorf("position %d: %w", pos, err)
			}
			if pos < first {
				continue
			}
			if err := checkTensor(&check, logits, 1, pos, false); err != nil {
				return err
			}
		}
		return nil
	}
	if t.Mode == "forward" || full {
		forward, ok := m.(batchForwarder)
		if !ok {
			return errors.New("this CPU model has no public full-row Forward API")
		}
		logits, err := forward.Forward(backend.NewContext().WithBackend(cpu), ids)
		if err != nil {
			return err
		}
		if full {
			t.BoundaryAPI = "Forward"
		}
		return checkTensor(&check, logits, len(ids), 0, t.Mode != "forward")
	}
	if d != nil {
		if t.Mode == "continuation" {
			logits := make([]float32, vocab)
			if err := d.StepNLastInto(ids[:first+1], 0, logits); err != nil {
				return err
			}
			if err := verify(&check, first, logits); err != nil {
				return err
			}
			for pos := first + 1; pos < len(ids); pos++ {
				if err := d.StepInto(ids[pos], pos, logits); err != nil {
					return fmt.Errorf("position %d: %w", pos, err)
				}
				if err := verify(&check, pos, logits); err != nil {
					return err
				}
			}
			return nil
		}
		if t.Mode == "last" {
			logits, err := d.StepNLast(ids, 0)
			if err != nil {
				return err
			}
			return verify(&check, len(ids)-1, logits)
		}
		if t.Mode == "prefill" {
			logits, err := d.StepN(ids, 0)
			if err != nil {
				return err
			}
			if len(logits)/len(ids) != vocab || len(logits)%len(ids) != 0 {
				return fmt.Errorf("Metal returned %d logits for %d rows of width %d", len(logits), len(ids), vocab)
			}
			for pos := range ids {
				if err := verify(&check, pos, logits[pos*vocab:(pos+1)*vocab]); err != nil {
					return err
				}
			}
		} else {
			for pos, id := range ids {
				logits, err := d.Step(id, pos)
				if err != nil {
					return fmt.Errorf("position %d: %w", pos, err)
				}
				if err := verify(&check, pos, logits); err != nil {
					return err
				}
			}
		}
		return nil
	}
	prompt, draws := ids[:1], len(ids)
	if t.Mode == "continuation" {
		prompt, draws = ids[:first+1], referenceRows
	} else if t.Mode != "step" {
		prompt, draws = ids, 1
	}
	s := teacher{ids: ids, pos: len(prompt) - 1, check: &check}
	if _, err := m.Generate(prompt, draws, &s, nlp.WithBackend(cpu)); err != nil {
		return err
	}
	if s.err != nil {
		return s.err
	}
	if len(t.Rows) != draws {
		return fmt.Errorf("expected %d sampled rows, got %d", draws, len(t.Rows))
	}
	return nil
}

func checkTensor(check *rowCheck, logits *tensor.Tensor, count, position int, lastOnly bool) error {
	want := tensor.Shape{count, check.vocab}
	if !logits.Shape().Equal(want) || logits.Dtype() != tensor.F32 {
		return fmt.Errorf("CPU returned %v %v, want float32 %v", logits.Dtype(), logits.Shape(), want)
	}
	x := logits.Contiguous()
	rows := x.Storage().F32()[x.Offset():][:x.Numel()]
	start := 0
	if lastOnly {
		start = count - 1
	}
	for i := start; i < count; i++ {
		if err := verify(check, position+i, rows[i*check.vocab:(i+1)*check.vocab]); err != nil {
			return err
		}
	}
	return nil
}

type teacher struct {
	ids   []int
	pos   int
	check *rowCheck
	err   error
}

func (s *teacher) SampleWithHistory(logits []float64, _ []int) int { return s.Sample(logits) }
func (s *teacher) Sample(logits []float64) int {
	if s.err != nil {
		return 0
	}
	if s.pos >= len(s.ids) {
		s.err = errors.New("decoder sampled beyond input")
		return 0
	}
	s.err = verify(s.check, s.pos, logits)
	s.pos++
	if s.pos < len(s.ids) {
		return s.ids[s.pos]
	}
	return 0
}
