package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func newCheck(t *testing.T, data []float32, vocab int) *rowCheck {
	t.Helper()
	var raw bytes.Buffer
	if err := binary.Write(&raw, binary.LittleEndian, data); err != nil {
		t.Fatal(err)
	}
	return &rowCheck{f: bytes.NewReader(raw.Bytes()), vocab: vocab, t: &trace{}, policy: policy{MinCosine: 0.995, MaxTV: 0.10}}
}

func TestTeacherReadsEveryReferenceRowAndForcesInput(t *testing.T) {
	check := newCheck(t, []float32{2, 1, 0, 0, 3, 1, 0, 1, 4}, 3)
	s := teacher{ids: []int{0, 2, 1}, check: check}
	// The first row predicts 0. The next input must still be the specified 2.
	if got := s.Sample([]float64{2, 1, 0}); got != 2 {
		t.Fatalf("teacher forced token = %d, want 2", got)
	}
	if got := s.SampleWithHistory([]float64{0, 3, 1}, []int{0, 2}); got != 1 {
		t.Fatalf("teacher forced token = %d, want 1", got)
	}
	s.Sample([]float64{0, 1, 4})
	if s.err != nil || len(check.t.Rows) != 3 || check.t.FirstOutOfTolerance != nil || check.t.FirstTopMismatch != nil {
		t.Fatalf("invalid teacher trace: %+v, error %v", check.t, s.err)
	}
	for i, r := range check.t.Rows {
		if r.Position != i || r.RefTop != i || r.GoTop != i || r.TV != 0 || r.MaxAbs != 0 || r.RelativeL2 != 0 {
			t.Fatalf("unexpected row %+v", r)
		}
	}
	s.Sample([]float64{0, 1, 4})
	if s.err == nil {
		t.Fatal("accepted a fourth sample on a three-token input")
	}
}

func TestFirstMismatchAndMaterialErrorCanOccurAtDifferentPositions(t *testing.T) {
	c := newCheck(t, []float32{1, 0.99, 2, -2, 4, -4}, 2)
	for i, got := range [][]float32{{0.99, 1}, {-2, 2}, {-4, 4}} {
		if err := verify(c, i, got); err != nil {
			t.Fatal(err)
		}
	}
	if c.t.FirstTopMismatch == nil || *c.t.FirstTopMismatch != 0 || c.t.FirstOutOfTolerance == nil || *c.t.FirstOutOfTolerance != 1 {
		t.Fatalf("unexpected first divergences: %+v", c.t)
	}
	if r := c.t.Rows[1]; r.RefMargin != 4 || r.MaxAbs != 4 || r.RelativeL2 != 2 || math.Abs(r.TV-math.Tanh(2)) > 1e-14 {
		t.Fatalf("unexpected metrics: %+v", r)
	}
}

func TestRejectInvalidTrace(t *testing.T) {
	for _, tc := range []struct {
		label    string
		ref, got []float32
		pos      int
	}{
		{"missing row", []float32{1, 2}, []float32{1, 2}, 1},
		{"wrong width", []float32{1, 2}, []float32{1}, 0},
		{"candidate NaN", []float32{1, 2}, []float32{1, float32(math.NaN())}, 0},
		{"reference infinity", []float32{1, float32(math.Inf(-1))}, []float32{1, 2}, 0},
	} {
		t.Run(tc.label, func(t *testing.T) {
			c := newCheck(t, tc.ref, 2)
			if err := verify(c, tc.pos, tc.got); err == nil || len(c.t.Rows) != 0 {
				t.Fatal("accepted invalid trace")
			}
		})
	}
}

func TestReferenceTokenMismatchPrecedesInference(t *testing.T) {
	dir := t.TempDir()
	inputs := filepath.Join(dir, "prompts.json")
	if err := os.WriteFile(inputs, []byte(`[[1,2],[3]]`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "reference.json"), []byte(`{"inputs":[[1,2],[2]],"vocab":4}`), 0600); err != nil {
		t.Fatal(err)
	}
	r := report{config: config{Model: "no-such-model", Backend: string(backend.CPU), Mode: "all", Reference: dir, Inputs: inputs}}
	if err := r.compare(); err == nil || !strings.Contains(err.Error(), "different token sequence") {
		t.Fatalf("mismatched reference was not rejected before model load: %v", err)
	}
}

func TestCPUFullContextScoresFinalInput(t *testing.T) {
	const capacity, vocab = 4, 12
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: vocab, Ctx: capacity, Dim: 32, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 32, Eps: 1e-5, RopeBase: 10000}, 3)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	var encoded bytes.Buffer
	if err := gguf.Write(&encoded, &gguf.File{Metadata: meta, Tensors: tensors}); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.ReadRaw(&encoded)
	if err != nil {
		t.Fatal(err)
	}
	quant, err := nlp.QuantModelFromGGUF(&gguf.RawFileHandle{RawFile: raw})
	if err != nil {
		t.Fatal(err)
	}
	defer quant.Close()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "case-0.f32"), make([]byte, 4*capacity*vocab), 0600); err != nil {
		t.Fatal(err)
	}
	r := report{config: config{Reference: dir, policy: policy{MinCosine: -1, MaxTV: 1}}}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend missing")
	}
	for _, mode := range []string{"step", "prefill"} {
		trace := trace{Mode: mode}
		if err := r.checkCase(&trace, []int{1, 2, 3, 4}, nil, quant, cpu); err != nil {
			t.Fatalf("%s: %v", mode, err)
		}
		wantRows := capacity
		if mode == "prefill" {
			wantRows = 1
		}
		if len(trace.Rows) != wantRows || trace.Rows[len(trace.Rows)-1].Position != capacity-1 || quant.(*nlp.QuantLlama).Config.Ctx != capacity {
			t.Fatalf("%s: expected final row at original capacity, got %+v", mode, trace)
		}
	}
	for _, held := range []int{0, 2} {
		r.ReferenceDetails = &referenceDetails{ContinuationTokens: &held}
		if err := os.WriteFile(filepath.Join(dir, "case-0.f32"), make([]byte, 4*(held+1)*vocab), 0600); err != nil {
			t.Fatal(err)
		}
		trace := trace{Mode: "continuation"}
		if err := r.checkCase(&trace, []int{1, 2, 3, 4}, nil, quant, cpu); err != nil {
			t.Fatal(err)
		}
		if len(trace.Rows) != held+1 || trace.Rows[0].Position != capacity-held-1 || trace.Rows[held].Position != capacity-1 || trace.BoundaryAPI != "DecodeStep" {
			t.Fatalf("held %d: %+v", held, trace)
		}
	}

}

func TestCPUQ8KSelection(t *testing.T) {
	const vocab = 64
	base, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: vocab, Ctx: 8, Dim: 256, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(base)
	formats := make(map[string]gguf.QuantType)
	for name, value := range tensors {
		if value.Ndim() == 2 {
			formats[name] = gguf.Q4_K
		}
	}
	var encoded bytes.Buffer
	if err := gguf.WriteQuantized(&encoded, &gguf.File{Metadata: meta, Tensors: tensors}, formats); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	r := report{config: config{
		Backend: string(backend.CPUQ8K), Mode: "step", Reference: dir,
		Model: filepath.Join(dir, "model.gguf"), Inputs: filepath.Join(dir, "prompts.json"),
		policy: policy{MinCosine: .999999, MaxTV: 1e-6},
	}}
	if err := os.WriteFile(r.Model, encoded.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(r.Inputs, []byte("[[3,7]]"), 0600); err != nil {
		t.Fatal(err)
	}
	manifest := []byte(`{"inputs":[[3,7]],"vocab":64,"microbatch":1}`)
	if err := os.WriteFile(filepath.Join(dir, "reference.json"), manifest, 0600); err != nil {
		t.Fatal(err)
	}
	q8, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		if err := r.compare(); err == nil || !strings.Contains(err.Error(), "not registered") {
			t.Fatalf("missing backend: %v", err)
		}
		return
	}
	raw, err := gguf.OpenRawModel(r.Model)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	dense := m.(*nlp.QuantLlama)
	cache := dense.NewCache()
	ctx := backend.NewContext().WithBackend(q8)
	var rows bytes.Buffer
	for i, token := range []int{3, 7} {
		out, err := dense.DecodeStep(ctx, cache, token, i)
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(&rows, binary.LittleEndian, out.Storage().F32()[out.Offset():][:vocab]); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "case-0.f32"), rows.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	before := backend.Default().Name()
	if err := r.compare(); err != nil {
		t.Fatal(err)
	}
	if r.ReferenceDetails == nil || r.ReferenceDetails.Microbatch != 1 {
		t.Fatalf("missing reference microbatch: %+v", r.ReferenceDetails)
	}
	if r.DefaultBackend != backend.CPUQ8K || backend.Default().Name() != before || len(r.Traces) != 1 {
		t.Fatalf("unexpected backend selection %+v", r)
	}
	tr := r.Traces[0]
	if tr.Error != "" || len(tr.Rows) != 2 || tr.FirstOutOfTolerance != nil {
		t.Fatalf("explicit Q8_K trace: %+v", tr)
	}
}

func TestRequireTop(t *testing.T) {
	c := newCheck(t, []float32{1, 0.99}, 2)
	if err := verify(c, 0, []float32{0.99, 1}); err != nil {
		t.Fatal(err)
	}
	c.t.ExpectedRows = 1
	r := report{Traces: []*trace{c.t}}
	if !r.passes() || c.t.FirstOutOfTolerance != nil {
		t.Fatal("near tie failed the distribution check")
	}
	r.RequireTop = true
	if r.passes() {
		t.Fatal("strict comparison ignored a changed winner")
	}
	c.t.FirstTopMismatch = nil
	if !r.passes() {
		t.Fatal("matching row failed strict comparison")
	}
	c.t.FirstOutOfTolerance = new(0)
	if r.passes() {
		t.Fatal("matching winner hid distribution drift")
	}
	c.t.FirstOutOfTolerance = nil
	c.t.ExpectedRows = 2
	if r.passes() {
		t.Fatal("accepted a missing row")
	}
}

func TestCompactReferenceUsesAbsolutePositions(t *testing.T) {
	// Two compact rows represent positions 5 and 6 of the original sequence.
	check := newCheck(t, []float32{0, 3, 1, 0}, 2)
	check.first = 5
	s := teacher{ids: []int{0, 1, 0, 0, 1, 0, 0}, pos: 5, check: check}
	if next := s.Sample([]float64{0, 3}); next != 0 {
		t.Fatalf("forced ID %d, want 0", next)
	}
	s.Sample([]float64{0, 1})
	if s.err != nil || len(check.t.Rows) != 2 || check.t.Rows[0].Position != 5 ||
		check.t.FirstTopMismatch == nil || *check.t.FirstTopMismatch != 6 {
		t.Fatalf("compact trace %+v, error %v", check.t, s.err)
	}
}

func TestCompactMetadataValidation(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "ids.json")
	if err := os.WriteFile(input, []byte("[[1,2]]"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ mode, extra, want string }{
		{"continuation", "", "requires reference metadata"},
		{"all", `,"continuation_tokens":-1`, "nonempty prompt"},
		{"all", `,"continuation_tokens":2`, "nonempty prompt"},
		{"step", `,"continuation_tokens":1`, "compact reference"},
	} {
		raw := `{"vocab":3,"inputs":[[1,2]]` + tc.extra + "}"
		if err := os.WriteFile(filepath.Join(dir, "reference.json"), []byte(raw), 0600); err != nil {
			t.Fatal(err)
		}
		r := report{config: config{Model: "unused", Inputs: input, Backend: string(backend.CPU), Mode: tc.mode, Reference: dir}}
		if err := r.compare(); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s %s: %v", tc.mode, tc.extra, err)
		}
	}
}
