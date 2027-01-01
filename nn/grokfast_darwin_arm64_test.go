package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/half"
)

// Exercise both signs, subnormals, integer boundaries and overflow
// on narrowing. Compare the unrounded state as well as output words.
func TestGrokfastHalfWords(t *testing.T) {
	const n = 2 * 0x7c00
	grad := make([]uint16, n)
	state := make([]float64, n)
	out := make([]uint16, n)
	hist := make([]uint16, n)
	for i := range grad {
		grad[i] = uint16(i % 0x7c00)
		if i >= 0x7c00 {
			grad[i] |= 0x8000
		}
		state[i] = float64(i%97-48) / 53
	}
	for i := range hist {
		hist[i] = grad[n-1-i]
	}
	alpha, lambda := .87, 2.1
	if got := grokfastEMA16(&out[0], &grad[0], &state[0], n, lambda, alpha, 1-alpha); got != n {
		t.Fatalf("EMA processed %d of %d", got, n)
	}
	for i, w := range grad {
		v := float64(half.WidenF16(w))
		want := math.FMA(alpha, float64(i%97-48)/53, (1-alpha)*v)
		if math.Float64bits(state[i]) != math.Float64bits(want) || out[i] != half.NarrowF16(float32(math.FMA(lambda, want, v))) {
			t.Fatalf("EMA word %04x", w)
		}
		state[i] = float64(i%97-48) / 53
	}
	if got := grokfastMA16(&out[0], &grad[0], &state[0], n, lambda, 3, &hist[0]); got != n {
		t.Fatalf("MA processed %d of %d", got, n)
	}
	for i, w := range grad {
		v := float64(half.WidenF16(w))
		want := float64(i%97-48)/53 - float64(half.WidenF16(grad[n-1-i])) + v
		if math.Float64bits(state[i]) != math.Float64bits(want) || hist[i] != w || out[i] != half.NarrowF16(float32(math.FMA(lambda, want/3, v))) {
			t.Fatalf("MA word %04x", w)
		}
		out[i] = grad[n-1-i]
	}
	if got := sgdHalfStep(&out[0], &grad[0], n, .07); got != n {
		t.Fatalf("SGD processed %d of %d", got, n)
	}
	for i, w := range grad {
		x := float64(half.WidenF16(grad[n-1-i]))
		want := half.NarrowF16(float32(math.FMA(-.07, float64(half.WidenF16(w)), x)))
		if out[i] != want {
			t.Fatalf("SGD word %04x got %04x want %04x", w, out[i], want)
		}
	}
}

func TestGrokfastHalfReplay(t *testing.T) {
	for _, kind := range []string{"ema", "ma", "sgd"} {
		var out, grad, hist [80]uint16
		var state [80]float64
		for i := range grad {
			grad[i] = 0x3c00
			hist[i] = 0x4000
			state[i] = 3
		}
		grad[37] = 0x7c01
		var done int
		switch kind {
		case "ema":
			done = grokfastEMA16(&out[0], &grad[0], &state[0], 80, 2, .75, .25)
		case "ma":
			done = grokfastMA16(&out[0], &grad[0], &state[0], 80, 2, 3, &hist[0])
		case "sgd":
			done = sgdHalfStep(&out[0], &grad[0], 80, .125)
		}
		if done != 32 {
			t.Fatalf("%s replay at %d", kind, done)
		}
		for i := done; i < len(out); i++ {
			if out[i] != 0 || hist[i] != 0x4000 || state[i] != 3 {
				t.Fatalf("%s changed index %d before replay", kind, i)
			}
		}
	}
}
