//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQwen2MoEMetalResidentSharedExpert(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	const vocab, dim, heads, kvHeads = 64, 256, 4, 2
	const hidden, shared, experts, topK = 96, 320, 16, 4
	base, err := nlp.NewMixtral(nlp.MixtralConfig{
		Vocab: vocab, Ctx: 64, Dim: dim, Heads: heads, KVHeads: kvHeads, Layers: 1,
		Hidden: hidden, Experts: experts, TopK: topK, Eps: 1e-5, RopeBase: 10000,
	}, 19)
	if err != nil {
		t.Fatal(err)
	}
	b := base.Blocks[0]
	sharedGate := tensor.New(tensor.F64, tensor.Shape{dim, 1})
	for i := range dim {
		sharedGate.SetF64(math.Sin(float64(i)*.07)*.125, i, 0)
	}
	qkvBias := func(width int, phase float64) *tensor.Tensor {
		bias := tensor.New(tensor.F64, tensor.Shape{width})
		for i := range width {
			bias.SetF64(math.Cos(float64(i)*.09+phase)*.01, i)
		}
		return bias
	}
	m := &nlp.Qwen2MoE{
		Config: nlp.Qwen2MoeConfig{Vocab: vocab, Ctx: 64, Dim: dim, Heads: heads, KVHeads: kvHeads, Layers: 1,
			Hidden: hidden, SharedHidden: shared, Experts: experts, TopK: topK, Eps: 1e-5, RopeBase: 10000},
		TokEmb: base.TokEmb, Norm: base.Norm, Out: base.Out,
		Blocks: []*nlp.Qwen2MoeBlock{{
			AttnNorm: b.AttnNorm, Wq: b.Wq, Wk: b.Wk, Wv: b.Wv, Wo: b.Wo,
			Bq: qkvBias(dim, 1), Bk: qkvBias(dim/2, 2), Bv: qkvBias(dim/2, 3),
			FFNNorm: b.FFNNorm, MoE: b.MoE, Shared: nn.NewSwiGLU(tensor.F64, dim, shared, 55),
			SharedGate: sharedGate,
		}},
	}
	d, err := NewQwen2MoEMetal(m)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if !d.residentMoE || d.kvStorage != kvF16 || d.moeSharedWidth != shared {
		t.Fatal("Qwen2-MoE did not allocate its resident experts and compact KV cache")
	}
	prompt := []int{1, 21, 43, 61}
	all := append(slices.Clone(prompt), 7)
	cpu, _ := backend.Get(backend.CPU)
	want, err := m.Forward(backend.NewContext().WithBackend(cpu), all)
	if err != nil {
		t.Fatal(err)
	}
	got, err := d.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	var next []float32
	if metal.RecorderProfilingAvailable() {
		var profile backend.RecorderProfile
		next, profile, err = d.ProfileMetalStep(7, len(prompt), 128)
		for _, label := range []string{"moe.route", "moe.gate_up", "moe.down", "moe.combine", "moe.shared.add"} {
			if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == label }) {
				t.Fatalf("missing Metal dispatch %s: %v", label, profile.Events)
			}
		}
	} else {
		next, err = d.Step(7, len(prompt))
	}
	if err != nil {
		t.Fatal(err)
	}
	var diff, norm float64
	for i, value := range append(got, next...) {
		ref := want.Storage().F64()[i]
		diff += (float64(value) - ref) * (float64(value) - ref)
		norm += ref * ref
	}
	if drift := math.Sqrt(diff / norm); math.IsNaN(drift) || drift > .015 {
		t.Fatalf("Qwen2-MoE relative L2 error against the CPU: %g", drift)
	}
}

func TestQuantMixtralMetalReportsIndexedDecode(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU reference backend unavailable")
	}
	prev := backend.Preference()
	backend.SetPreference(backend.CPU)
	defer backend.SetPreference(prev...)
	const vocab = 128
	cfg := nlp.MixtralConfig{Vocab: vocab, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 3, Hidden: 512, Experts: 8, TopK: 2, Eps: 1e-5, RopeBase: 10000}
	m, err := nlp.NewMixtral(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.QuantizeMixtral(m, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	// Exact ties in the first router exercise expert-index tie breaking.
	clear(model.Blocks[0].MoE.Router.Storage().F32())
	toQ6 := func(w *nn.QuantLinear) {
		t.Helper()
		decoded, err := gguf.Dequantize(w.Weight, w.QT, w.In*w.Out)
		if err != nil {
			t.Fatal(err)
		}
		w.Weight, err = gguf.Quantize(decoded, gguf.Q6_K)
		if err != nil {
			t.Fatal(err)
		}
		w.QT = gguf.Q6_K
	}
	// Cover Q6_K gate/up on the indexed route and Q6_K down on the grouped route.
	for _, expert := range model.Blocks[1].MoE.Experts {
		toQ6(expert.Gate)
		toQ6(expert.Up)
	}
	for _, expert := range model.Blocks[2].MoE.Experts {
		toQ6(expert.Down)
	}

	dec, err := NewQuantMixtralMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()
	if dec.kvStorage != kvF16 {
		t.Fatal("64-wide sparse decoder did not allocate its half KV cache")
	}

	// 64 prompt rows exercise GPU expert grouping. The later append and
	// decode both use the indexed small-batch path.
	prompt := make([]int, 64)
	for i := range prompt {
		prompt[i] = (1 + i*29) % vocab
	}
	allTokens := append(slices.Clone(prompt), 7, 9, 13)
	want, err := model.Forward(backend.NewContext().WithBackend(cpu), allTokens)
	if err != nil {
		t.Fatal(err)
	}
	compare := func(pos int, logits []float32) {
		t.Helper()
		var difference, reference float64
		for i, got := range logits {
			expected := float64(want.Storage().F32()[pos*vocab+i])
			delta := float64(got) - expected
			difference += delta * delta
			reference += expected * expected
		}
		nrmse := math.Sqrt(difference / reference)
		if math.IsNaN(nrmse) || nrmse > 0.003 {
			t.Fatalf("Metal quantized Mixtral NRMSE at row %d: %g", pos, nrmse)
		}
	}
	old := dec.ops.newRecorder
	var prefill backend.RecorderProfile
	if metal.RecorderProfilingAvailable() {
		dec.ops.newRecorder = func() (recorder, error) {
			return dec.ops.newProfilingRecorder(512, &prefill)
		}
	}
	logits, err := dec.StepN(prompt, 0)
	dec.ops.newRecorder = old
	if err != nil {
		t.Fatal(err)
	}
	if metal.RecorderProfilingAvailable() {
		grouped := 0
		for _, event := range prefill.Events {
			if event.Label == "moe.grouped_mm" {
				grouped++
			}
		}
		if grouped != 6 {
			t.Fatalf("got %d grouped matrix dispatches for the Q4_K and mixed Q4_K/Q6_K layers", grouped)
		}
	}
	compare(0, logits)
	logits, err = dec.StepN(allTokens[len(prompt):len(allTokens)-1], len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	compare(len(prompt), logits)

	at := len(allTokens) - 1
	if !metal.RecorderProfilingAvailable() {
		logits, err := dec.Step(allTokens[at], at)
		if err != nil {
			t.Fatal(err)
		}
		compare(at, logits)
		return
	}
	logits, profile, err := dec.ProfileMetalStep(allTokens[at], at, 512)
	if err != nil {
		t.Fatal(err)
	}
	compare(at, logits)
	gateUp := 0
	for _, event := range profile.Events {
		if event.Label == "moe.gate_up" {
			gateUp++
		}
	}
	if gateUp != cfg.Layers {
		t.Fatalf("got %d gate/up dispatches for %d MoE layers", gateUp, cfg.Layers)
	}
}

func TestQuantMixtralMetalQ3K(t *testing.T) {
	testQuantMixtralMetalDown(t, 768, gguf.Q3_K, 2)
	testQuantMoEMetalMappedGGUF(t, "llama", 4, 2, gguf.Q3_K)
}

func TestQuantMixtralMetalQ6Down768(t *testing.T) {
	testQuantMixtralMetalDown(t, 768, gguf.Q6_K, 1)
}

func TestQuantMixtralMetalQ5Down512(t *testing.T) {
	testQuantMixtralMetalDown(t, 512, gguf.Q5_K, 2)
}

func testQuantMixtralMetalDown(t *testing.T, hidden int, qt gguf.QuantType, topK int) {
	t.Helper()
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	const vocab = 64
	m, err := nlp.NewMixtral(nlp.MixtralConfig{Vocab: vocab, Ctx: 16, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: hidden, Experts: 2, TopK: topK, Eps: 1e-5, RopeBase: 10000}, 19)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.QuantizeMixtral(m, qt)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	clear(model.Blocks[0].MoE.Router.Storage().F32())
	d, err := NewQuantMixtralMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU reference backend unavailable")
	}
	tokens := []int{1, 21, 43, 61}
	reference, err := model.Forward(backend.NewContext().WithBackend(cpu), tokens)
	if err != nil {
		t.Fatal(err)
	}
	for pos, token := range tokens {
		got, err := d.Step(token, pos)
		if err != nil {
			t.Fatal(err)
		}
		var difference, magnitude float64
		for i, v := range got {
			want := float64(reference.Storage().F32()[pos*vocab+i])
			delta := float64(v) - want
			difference += delta * delta
			magnitude += want * want
		}
		if nrmse := math.Sqrt(difference / magnitude); math.IsNaN(nrmse) || nrmse > 0.003 {
			t.Fatalf("indexed type %d at row %d differs from CPU reference: %g", qt, pos, nrmse)
		}
	}
}

func TestQuantMixtralMetalMappedGGUF(t *testing.T) {
	testQuantMoEMetalMappedGGUF(t, "llama", 4, 2, gguf.Q4_K)
}

func TestQuantQwen3MoEMetalMappedGGUF(t *testing.T) {
	testQuantMoEMetalMappedGGUF(t, "qwen3moe", 128, 8, gguf.Q4_K)
}

func TestQuantQwenMetalRouting256Ties(t *testing.T) {
	testQuantMoEMetalMappedGGUF(t, "qwen3moe", 256, 8, gguf.Q4_K)
}

func TestQuantQwen2MoEMetalMappedGGUF(t *testing.T) {
	t.Run("Q5_0Down", func(t *testing.T) { testQuantMoEMetalMappedGGUF(t, "qwen2moe", 16, 4, gguf.Q5_0) })
	t.Run("Q8_0Down", func(t *testing.T) { testQuantMoEMetalMappedGGUF(t, "qwen2moe", 16, 4, gguf.Q8_0) })
}

func checkMoELogits(t *testing.T, name string, got, want []float32, limit float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d logits, want %d", name, len(got), len(want))
	}
	var error2, magnitude2 float64
	for i, v := range want {
		delta := float64(got[i]) - float64(v)
		error2 += delta * delta
		magnitude2 += float64(v) * float64(v)
	}
	if nrmse := math.Sqrt(error2 / magnitude2); math.IsNaN(nrmse) || nrmse > limit {
		t.Fatalf("%s NRMSE: %g, limit %g", name, nrmse, limit)
	}
}

func testQuantMoEMetalMappedGGUF(t *testing.T, arch string, experts, topK int, downType gguf.QuantType) {
	t.Helper()
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	hidden := 256
	if arch == "qwen2moe" {
		hidden = 128
	}
	m, err := nlp.NewMixtral(nlp.MixtralConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: hidden, Experts: experts, TopK: topK, Eps: 1e-5, RopeBase: 10000}, 19)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.MixtralToGGUF(m)
	if experts == 256 {
		// Give experts on both sides of index 128 the same scores,
		// including ties at the cutoff of the selected set.
		router := tensor.New(tensor.F32, tensor.Shape{experts, m.Config.Dim})
		for expert := range experts {
			router.Storage().F32()[expert*m.Config.Dim] = float32(expert%31-15) / 32
		}
		tensors["blk.0.ffn_gate_inp.weight"] = router
	}
	if arch != "llama" {
		for key, value := range meta {
			if suffix, ok := strings.CutPrefix(key, "llama."); ok {
				meta[arch+"."+suffix] = value
				delete(meta, key)
			}
		}
		meta["general.architecture"] = arch
	}
	if arch == "qwen3moe" {
		meta["qwen3moe.expert_feed_forward_length"] = uint32(m.Config.Hidden)
		meta["qwen3moe.attention.key_length"] = uint32(128)
		meta["qwen3moe.attention.value_length"] = uint32(128)
		meta["qwen3moe.rope.dimension_count"] = uint32(128)
		matrix := func(rows, cols int, phase float64) *tensor.Tensor {
			data := make([]float32, rows*cols)
			for i := range data {
				data[i] = float32(math.Sin(float64(i)*0.031+phase)) * 0.03
			}
			return tensor.WrapFloat32(tensor.Shape{rows, cols}, data)
		}
		tensors["blk.0.attn_q.weight"] = matrix(512, 256, 1)
		tensors["blk.0.attn_k.weight"] = matrix(256, 256, 2)
		tensors["blk.0.attn_v.weight"] = matrix(256, 256, 3)
		tensors["blk.0.attn_output.weight"] = matrix(256, 512, 4)
		for _, name := range []string{"blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"} {
			gain := make([]float32, 128)
			for i := range gain {
				gain[i] = 0.75 + float32(i)/256
			}
			tensors[name] = tensor.WrapFloat32(tensor.Shape{128}, gain)
		}
	}
	if arch == "qwen2moe" {
		const shared = 512
		meta[arch+".feed_forward_length"] = uint32(shared)
		values := func(shape tensor.Shape, phase float64) *tensor.Tensor {
			x := tensor.New(tensor.F32, shape)
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = .05 * float32(math.Sin(float64(i)*.031+phase))
			}
			return x
		}
		tensors["blk.0.attn_q.bias"] = values(tensor.Shape{256}, 1)
		tensors["blk.0.attn_k.bias"] = values(tensor.Shape{128}, 2)
		tensors["blk.0.attn_v.bias"] = values(tensor.Shape{128}, 3)
		tensors["blk.0.ffn_gate_shexp.weight"] = values(tensor.Shape{shared, 256}, 4)
		tensors["blk.0.ffn_up_shexp.weight"] = values(tensor.Shape{shared, 256}, 5)
		tensors["blk.0.ffn_down_shexp.weight"] = values(tensor.Shape{256, shared}, 6)
		tensors["blk.0.ffn_gate_inp_shexp.weight"] = values(tensor.Shape{256}, 7)
	}
	types := make(map[string]gguf.QuantType)
	for name, tensor := range tensors {
		if tensor.Ndim() >= 2 && (arch != "llama" || name != "token_embd.weight") && !strings.HasSuffix(name, "ffn_gate_inp.weight") {
			types[name] = gguf.Q4_K
		}
	}
	if arch == "llama" {
		types["blk.0.ffn_down_exps.weight"] = downType
	}
	if arch == "qwen2moe" {
		types["blk.0.ffn_down_exps.weight"] = downType
		types["blk.0.attn_v.weight"] = gguf.Q8_0
	}
	file, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	writeErr := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, types)
	closeErr := file.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
	raw, err := gguf.OpenRaw(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if arch == "llama" {
		profile, err := ProfileGGUF(raw)
		if err != nil {
			t.Fatal(err)
		}
		if profile.architecture != "mixtral" || profile.Batchable {
			t.Fatalf("unexpected Mixtral profile: %+v", profile)
		}
	}
	loaded, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	model, ok := loaded.(*nlp.QuantMixtral)
	if !ok {
		t.Fatalf("expected a routed model, got %T", loaded)
	}
	tokenTable, ok := model.MappedEmbedding()
	rawEmbedding := raw.Tensors["token_embd.weight"]
	if !ok || model.TokEmb != nil || &tokenTable.Data[0] != &rawEmbedding.Data[0] {
		t.Fatal("GGUF constructor did not retain the mapped embedding")
	}
	rawGate := raw.Tensors["blk.0.ffn_gate_exps.weight"].Data
	if &model.Blocks[0].MoE.Experts[0].Gate.Weight[0] != &rawGate[0] {
		t.Fatal("GGUF constructor copied the expert bank")
	}
	uploaded, err := NewQuantMixtralMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer uploaded.Release()
	mapped, err := NewMetalFromGGUF(raw, 48)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Release()
	if mapped.Ctx() != 48 {
		t.Fatalf("mapped context is %d, want 48", mapped.Ctx())
	}
	prompt := []int{1, 21, 76, 43}
	if arch == "qwen2moe" {
		for len(prompt) < 40 {
			prompt = append(prompt, 1+(len(prompt)*31)%127)
		}
	}
	packedRows := make([]float32, len(prompt)*model.Config.Dim)
	if err := mapped.gatherEmbeddings(packedRows, prompt); err != nil {
		t.Fatal(err)
	}
	denseEmbedding, err := rawEmbedding.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	for i, token := range prompt {
		width := model.Config.Dim
		if !slices.Equal(packedRows[i*width:(i+1)*width], denseEmbedding.Storage().F32()[token*width:(token+1)*width]) {
			t.Fatalf("mapped embedding row %d differs from dense dequantization", token)
		}
	}
	want, err := uploaded.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	var profile backend.RecorderProfile
	profiled := arch == "qwen2moe" && metal.RecorderProfilingAvailable()
	regular := mapped.ops.newRecorder
	if profiled {
		mapped.ops.newRecorder = func() (recorder, error) {
			return (metal.Backend{}).NewDecodeProfilingRecorder(128, &profile)
		}
	}
	got, err := mapped.StepN(prompt, 0)
	mapped.ops.newRecorder = regular
	if err != nil {
		t.Fatal(err)
	}
	if profiled && !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool {
		return e.Label == "moe.grouped_mm"
	}) {
		t.Fatal("expected grouped Qwen2-MoE projections during prefill")
	}
	if !slices.Equal(got, want) {
		t.Fatal("mapped and uploaded experts produced different logits")
	}
	last, err := mapped.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(last, got[len(got)-len(last):]) {
		t.Fatal("selected expert logits differ from the final full-prefill row")
	}
	if arch != "llama" || downType == gguf.Q3_K {
		if mapped.kvStorage != kvF16 || (arch == "qwen3moe" && (mapped.qDim != 512 || mapped.dk != 128)) {
			t.Fatalf("%s Metal geometry: query width %d, head width %d, cache %d", arch, mapped.qDim, mapped.dk, mapped.kvStorage)
		}
		if arch == "qwen2moe" && (!mapped.moeRaw || mapped.blocks[0].moeSharedGate == nil ||
			mapped.blocks[0].qBias == nil || mapped.blocks[0].kBias == nil || mapped.blocks[0].vBias == nil) {
			t.Fatal("missing raw routing, shared sigmoid expert or QKV biases in the recorded Qwen2-MoE decoder")
		}
		if shared := mapped.blocks[0].moeShared; arch == "qwen2moe" && metal.SupportsPackedSwiGLU() && (shared.wGU == nil || shared.wG == nil || shared.wU == nil) {
			t.Fatal("the Qwen2-MoE shared expert was not packed into one gate and up weight")
		}
		withNext := append(prompt, 32)
		cpu, _ := backend.Get(backend.CPU)
		ref, err := model.Forward(backend.NewContext().WithBackend(cpu), withNext)
		if err != nil {
			t.Fatal(err)
		}
		next, err := mapped.Step(32, len(prompt))
		if err != nil {
			t.Fatal(err)
		}
		want := ref.Storage().F32()
		checkMoELogits(t, arch+" Metal prefill and decode", append(got, next...), want, 0.003)
		// The shared expert is a small part of each logit. Qwen2-MoE decodes
		// near 4e-4, and a shared expert that reads half its width gives 2e-3.
		limit := 0.003
		if arch == "qwen2moe" {
			limit = 0.001
		}
		checkMoELogits(t, arch+" Metal decode", next, want[len(got):], limit)

		// SIMD prefill can round both K-quant operands to half. Decode
		// uses float inputs, so anchor it to the reference forward pass.
		oracle, err := model.Forward(backend.NewContext().WithBackend(backend.Reference()), withNext)
		if err != nil {
			t.Fatal(err)
		}
		full := oracle.Storage().F32()
		if len(full) != len(withNext)*model.Config.Vocab {
			t.Fatalf("reference has %d logits, want %d", len(full), len(withNext)*model.Config.Vocab)
		}
		checkMoELogits(t, arch+" CPU prefill vs reference", want, full, 0.001)
		// Bound isolated errors that a global average could hide.
		maxError := 1e-4
		if _, accelerated := cpu.(backend.QuantMatMuler); accelerated && arch == "qwen2moe" {
			maxError = 0.005
		}
		for i, v := range full {
			if diff := math.Abs(float64(v - want[i])); diff > maxError {
				t.Fatalf("%s CPU prefill logit %d differs from reference by %g", arch, i, diff)
			}
		}
		cache := model.NewCache()
		ctx := backend.NewContext().WithBackend(cpu)
		for i, token := range withNext {
			row, err := model.DecodeStep(ctx, cache, token, i)
			if err != nil {
				t.Fatal(err)
			}
			logits := row.Storage().F32()
			if len(logits) != model.Config.Vocab {
				t.Fatalf("CPU decode row %d has %d logits, want %d", i, len(logits), model.Config.Vocab)
			}
			for j, v := range logits {
				if diff := math.Abs(float64(v - full[i*model.Config.Vocab+j])); math.IsNaN(diff) || diff > 1e-4 {
					t.Fatalf("mapped CPU decode row %d logit %d differs from reference by %g", i, j, diff)
				}
			}
		}
	}
}

func TestDeepSeekV2MetalResidentExperts(t *testing.T) {
	t.Run("LowRank", func(t *testing.T) { testDeepSeekV2MetalResidentExperts(t, false, nlp.DeepSeekV2YaRN{}) })
	t.Run("Direct", func(t *testing.T) { testDeepSeekV2MetalResidentExperts(t, true, nlp.DeepSeekV2YaRN{}) })
	t.Run("DirectYaRN", func(t *testing.T) {
		testDeepSeekV2MetalResidentExperts(t, true, nlp.DeepSeekV2YaRN{
			Scale: 40, OriginalContext: 4096, BetaFast: 32, BetaSlow: 1, LogMultiplier: .0707,
		})
	})
}

func testDeepSeekV2MetalResidentExperts(t *testing.T, direct bool, yarn nlp.DeepSeekV2YaRN) {
	t.Helper()
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	tensors, _, err := safetensors.LoadFile("../testdata/deepseekv2moe_hf.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	config := nlp.DeepSeekV2Config{
		Heads: 4, QLoraRank: 24, KVLoraRank: 16,
		QKNope: 16, QKRope: 8, VHead: 16,
		Eps: 1e-6, RopeBase: 10000, Ctx: 32,
		FirstKDense: 1, NRoutedExperts: 4, NSharedExperts: 1,
		TopK: 2, MoEHidden: 32, RoutedScale: 1.0, YaRN: yarn,
	}
	if direct {
		config.QLoraRank = 0
		dim := tensors["model.embed_tokens.weight"].Shape()[1]
		width := config.Heads * (config.QKNope + config.QKRope)
		for layer := range 2 {
			prefix := fmt.Sprintf("model.layers.%d.self_attn.", layer)
			for _, name := range []string{"q_a_proj.weight", "q_a_layernorm.weight", "q_b_proj.weight"} {
				delete(tensors, prefix+name)
			}
			weight := tensor.New(tensor.F64, tensor.Shape{width, dim})
			for i := range weight.Storage().F64() {
				weight.Storage().F64()[i] = .08 * math.Sin(float64(i+layer)*.91)
			}
			tensors[prefix+"q_proj.weight"] = weight
		}
	}
	model, err := nlp.DeepSeekV2FromHF(tensors, config)
	if err != nil {
		t.Fatal(err)
	}
	decoder, err := NewDeepSeekV2Metal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer decoder.Release()
	if !decoder.residentMoE || decoder.blocks[0].moeBank != nil || decoder.blocks[1].moeBank == nil {
		t.Fatal("expected a dense first block and a resident expert bank in the second block")
	}

	if direct && (!slices.Equal(model.Blocks[0].Wq.Shape(), []int{model.Config.Dim, config.Heads * (config.QKNope + config.QKRope)}) ||
		decoder.mlaCQ != nil || decoder.blocks[0].wqA != nil || decoder.blocks[0].wqB != nil) {
		t.Fatal("direct query did not bypass the low-rank projections")
	}
	prompt := []int{3, 7, 1, 9, 4}
	const nextToken = 11
	all := append(slices.Clone(prompt), nextToken)
	ref, err := model.Forward(backend.NewContext().WithBackend(backend.Reference()), all)
	if err != nil {
		t.Fatal(err)
	}
	prefill, err := decoder.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	var next []float32
	if metal.RecorderProfilingAvailable() {
		var profile backend.RecorderProfile
		next, profile, err = decoder.ProfileMetalStep(nextToken, len(prompt), 128)
		if err != nil {
			t.Fatal(err)
		}
		for _, label := range []string{"mla.cache.prepare", "mha.rect", "moe.route", "moe.gate_up", "moe.down", "moe.combine"} {
			if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == label
			}) {
				t.Fatalf("missing Metal dispatch %s: %v", label, profile.Events)
			}
		}
	} else {
		next, err = decoder.Step(nextToken, len(prompt))
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(prefill)+len(next) != ref.Numel() {
		t.Fatalf("Metal returned %d logits, want %d", len(prefill)+len(next), ref.Numel())
	}
	var errorSquared, normSquared float64
	for i, value := range append(prefill, next...) {
		want := ref.AtF64(i/model.Config.Vocab, i%model.Config.Vocab)
		delta := float64(value) - want
		errorSquared += delta * delta
		normSquared += want * want
	}
	relative := math.Sqrt(errorSquared / normSquared)
	if !(relative < .015) {
		t.Fatalf("Metal DeepSeek-V2 relative L2 error against the CPU: %g", relative)
	}
	t.Logf("DeepSeek-V2 prefill and decode relative L2 error: %.6g", relative)
}
