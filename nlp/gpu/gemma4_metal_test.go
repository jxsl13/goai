//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func TestGemma4MetalGGUF(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, name := range []string{"dense", "routed"} {
		t.Run(name, func(t *testing.T) {
			raw := testutil.Gemma4Fixture(t, name == "routed")
			d, err := NewMetalFromGGUF(raw, 6)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(d.Release)
			m, err := nlp.QuantModelFromGGUF(raw)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = m.Close() })
			prompt := []int{3, 5, 1, 9}
			if d.Ctx() != 6 || d.Vocab() != 16 {
				t.Fatalf("unexpected context or vocabulary %d/%d", d.Ctx(), d.Vocab())
			}
			all, err := d.StepN(prompt, 0)
			if err != nil {
				t.Fatal(err)
			}
			last, err := d.StepNLast(prompt, 0)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range all[len(all)-d.Vocab():] {
				delta := math.Abs(float64(v - last[i]))
				if math.IsNaN(delta) || delta > 1e-4 {
					t.Fatalf("last logit %d differs by %g", i, delta)
				}
			}
			if _, err := d.Step(2, len(prompt)); err != nil {
				t.Fatal(err)
			}
			got, err := d.Generate(prompt, 2, nlp.Greedy())
			if err != nil {
				t.Fatal(err)
			}
			want, err := m.Generate(prompt, 2, nlp.Greedy(), nlp.WithBackend(backend.Reference()))
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("Metal sequence %v, want %v", got, want)
			}
		})
	}
}
