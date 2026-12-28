package nlp

import (
	"math"
	"reflect"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Exercise each attention layout as the terminal layer. The fixture's
// actual last layer has only a sliding window.
func TestDeepSeekV4TrailingQueries(t *testing.T) {
	for _, quantized := range []bool{false, true} {
		m := loadDeepSeekV4Fixture(t, quantized)
		ctx := NewQuantProjectionContext(m.Out)
		for l, ratio := range m.Config.Ratios {
			full, tail := m.NewDecodeState(), m.NewDecodeState()
			rates := m.rates
			if ratio != 0 {
				rates = m.compRates
			}
			for _, tc := range []struct{ rows, queries int }{{33, 0}, {105, 1}, {5, 0}, {7, 1}, {1, 1}} {
				h := tensor.New(tensor.F32, tensor.Shape{tc.rows, m.Config.Dim})
				data := h.Storage().F32()
				for i := range data {
					data[i] = float32(math.Sin(float64(i+full.pos) * .073))
				}
				angles := ropeAngles(rates, full.pos, tc.rows)
				all, err := m.attend(ctx, *full, l, h, angles, tc.rows)
				if err != nil {
					t.Fatal(err)
				}
				got, err := m.attend(ctx, *tail, l, h, angles, tc.queries)
				if err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(full.layers[l], tail.layers[l]) {
					t.Fatalf("quantized=%v layer %d position %d: cache changed", quantized, l, full.pos)
				}
				if len(got) != tc.queries*m.Config.Dim {
					t.Fatalf("layer %d: got %d outputs", l, len(got))
				}
				want := all[len(all)-len(got):]
				for i, v := range got {
					if !(math.Abs(float64(v-want[i])) <= 1e-4) {
						t.Fatalf("quantized=%v layer %d position %d output %d: %g vs %g", quantized, l, full.pos, i, v, want[i])
					}
				}
				full.pos += tc.rows
				tail.pos += tc.rows
			}
		}
	}
}
