package nlp

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantGemma4Decode(t *testing.T) {
	for _, name := range []string{"dense", "routed"} {
		t.Run(name, func(t *testing.T) {
			raw := testutil.Gemma4Fixture(t, name == "routed")
			model, err := QuantModelFromGGUF(raw)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = model.Close() })
			m := model.(*quantGemmaText)
			if m.layers[0].attention.width != 256 || m.layers[1].attention.width != 512 || m.layers[1].v != nil {
				t.Fatal("incorrect local and global attention geometry")
			}
			if m.layers[1].attention.frequencies[64] >= 1e-29 {
				t.Fatal("global RoPE frequency divisor was ignored")
			}
			if &m.embedding.Data[0] != &m.output.Weight[0] {
				t.Fatal("LM head must borrow the tied embedding bytes")
			}

			ctx := backend.NewContext().WithBackend(backend.Reference())
			prompt := []int{3, 5, 1, 9}
			full, prefill := m.newDecode(), m.newDecode()
			var want, got *tensor.Tensor
			for i, token := range prompt {
				want, err = m.decode(ctx, full, token, true)
				if err != nil {
					t.Fatal(err)
				}
				got, err = m.decode(ctx, prefill, token, i == len(prompt)-1)
				if err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(gemmaTextData(want), gemmaTextData(got)) {
				t.Fatal("cache-only prefill changed the logits")
			}
			batched := m.newDecode()
			if err := m.prefill(ctx, batched, new(gemmaTextPrefill), prompt[:2]); err != nil {
				t.Fatal(err)
			}
			for i := 2; i < len(prompt); i++ {
				got, err = m.decode(ctx, batched, prompt[i], i == len(prompt)-1)
				if err != nil {
					t.Fatal(err)
				}
			}
			for i, v := range gemmaTextData(got) {
				if delta := float64(v - gemmaTextData(want)[i]); math.IsNaN(delta) || math.Abs(delta) > 2e-6 {
					t.Fatalf("batched prefill logit %d differs by %g", i, delta)
				}
			}
			local, global := prefill.cache[0], prefill.cache[1]
			if len(local.key) != 2*512 || len(local.value) != len(local.key) ||
				len(global.key) != len(prompt)*512 || len(global.value) != len(global.key) {
				t.Fatal("local cache must retain two rows while global cache grows")
			}
			if slices.Equal(global.key, global.value) {
				t.Fatal("shared K/V projection must apply different transforms")
			}
			for _, v := range gemmaTextData(got) {
				if math.IsNaN(float64(v)) || math.Abs(float64(v)) > m.logitCap {
					t.Fatalf("invalid softcapped logit %g", v)
				}
			}
			var seen []int
			out, err := model.Generate(prompt, 1, Greedy(), WithBackend(backend.Reference()), WithTokenCallback(func(token int) bool {
				seen = append(seen, token)
				return false
			}))
			if err != nil {
				t.Fatal(err)
			}
			if len(out) != len(prompt)+1 || out[len(prompt)] != sampleToken(Greedy(), want, prompt) {
				t.Fatalf("unexpected greedy result %v", out)
			}
			if !slices.Equal(seen, out[len(prompt):]) {
				t.Fatalf("callback saw %v, want %v", seen, out[len(prompt):])
			}
		})
	}
}

func TestQuantGemma4RejectsMalformedExperts(t *testing.T) {
	raw := testutil.Gemma4Fixture(t, true)
	bank := raw.Tensors["blk.0.ffn_gate_up_exps.weight"]
	bank.Data = bank.Data[:len(bank.Data)-1]
	raw.Tensors["blk.0.ffn_gate_up_exps.weight"] = bank
	if _, err := QuantModelFromGGUF(raw); err == nil {
		t.Fatal("truncated fused expert bank was accepted")
	}
}

func TestQuantGemma4EagerSequence(t *testing.T) {
	m, err := loadQuantGemmaText(testutil.Gemma4Fixture(t, true))
	if err != nil {
		t.Fatal(err)
	}
	ctx := backend.NewContext().WithBackend(backend.Reference())
	d, err := m.OpenEagerDecode(ctx, 4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.Close() })
	prompt := []int{3, 5, 1}
	all, last := make([]float32, len(prompt)*d.Vocab), make([]float32, d.Vocab)
	if err := d.Step(prompt, 0, false, false, all); err != nil {
		t.Fatal(err)
	}
	if err := d.Step(prompt, 0, true, false, last); err != nil {
		t.Fatal(err)
	}
	for i, v := range all[2*d.Vocab:] {
		if delta := float64(v - last[i]); math.IsNaN(delta) || math.Abs(delta) > 2e-6 {
			t.Fatalf("last logit %d differs by %g", i, delta)
		}
	}
	if err := d.Step([]int{9}, 2, true, false, last); err == nil {
		t.Fatal("expected a rejected position behind the cache")
	}
	if err := d.Step([]int{9}, 3, true, false, last); err != nil {
		t.Fatal(err)
	}
	if err := d.Step([]int{9}, 4, true, false, last); err == nil {
		t.Fatal("expected the context limit to be enforced")
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if err := d.Step(prompt, 0, true, false, last); err == nil {
		t.Fatal("expected a closed engine to reject a restart")
	}
}

func TestQuantGemma4PrefillAcrossWindow(t *testing.T) {
	for _, tc := range []struct {
		name   string
		window int
		routed bool
	}{
		{"dense", 3, false},
		{"routed", 5, true},
		{"single_row_window", 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := testutil.Gemma4Fixture(t, tc.routed)
			raw.Metadata["gemma4.context_length"] = uint32(64)
			raw.Metadata["gemma4.attention.sliding_window"] = uint32(tc.window)
			m, err := loadQuantGemmaText(raw)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = m.Close() })
			ctx := backend.NewContext().WithBackend(backend.Reference())
			full, batched := m.newDecode(), m.newDecode()
			var work gemmaTextPrefill
			check := func(label string, got, want []float32) {
				t.Helper()
				if len(got) != len(want) {
					t.Fatalf("%s at position %d: length %d, want %d", label, full.position, len(got), len(want))
				}
				for i, v := range got {
					if diff := math.Abs(float64(v - want[i])); !(diff <= 4e-6) {
						t.Fatalf("%s at position %d index %d: abs error %g", label, full.position, i, diff)
					}
				}
			}
			for _, count := range []int{2, 4, 2, 7} {
				tokens := make([]int, count)
				for i := range tokens {
					tokens[i] = (3 + 7*full.position) % 16
					if _, err := m.decode(ctx, full, tokens[i], false); err != nil {
						t.Fatal(err)
					}
				}
				if err := m.prefill(ctx, batched, &work, tokens); err != nil {
					t.Fatal(err)
				}
				for i := range full.cache {
					// The scalar reference stores local rows in physical ring order
					// and appends every row of the global, shared-projection layer.
					check("keys", batched.cache[i].key, full.cache[i].key)
					check("values", batched.cache[i].value, full.cache[i].value)
				}
				token := (1 + 3*full.position) % 16
				want, err := m.decode(ctx, full, token, true)
				if err != nil {
					t.Fatal(err)
				}
				got, err := m.decode(ctx, batched, token, true)
				if err != nil {
					t.Fatal(err)
				}
				check("continuation logits", gemmaTextData(got), gemmaTextData(want))
			}
		})
	}
}
