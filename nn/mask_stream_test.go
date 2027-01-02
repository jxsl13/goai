package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestMaskStreamOffsets(t *testing.T) {
	for _, seed := range []uint64{0, 42, ^uint64(0)} {
		initial := maskState{seed, 0xd709}
		serial := rand.NewPCG(seed, initial.lo)
		pos := 0
		for _, n := range []int{0, 1, 7, 255, 256, 1023, 1024, 32767, 32768, 32769, 100003, 524289} {
			for ; pos < n; pos++ {
				serial.Uint64()
			}
			got := maskJump(n).apply(initial)
			want, ok := readMaskState(serial)
			if !ok || got != want {
				t.Fatalf("seed %d offset %d got %v want %v", seed, n, got, want)
			}
		}
	}
}

func TestMaskStreamBoundary(t *testing.T) {
	for _, word := range []uint64{0, 1, 2, 1 << 52, maskBits, 0xdeadbeef12345678} {
		at := float64(word&maskBits) / (1 << 53)
		for _, rate := range []float64{at, math.Nextafter(at, 0), math.Nextafter(at, 1), math.SmallestNonzeroFloat64, math.Nextafter(1, 0)} {
			if (keepBits(word, maskThreshold(rate)) != 0) != (at >= rate) {
				t.Fatalf("word %x rate %.17g", word, rate)
			}
		}
	}
}

func TestDropoutMaskStream(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		d := NewDropout(.1, 33)
		ref := rand.NewPCG(33, 0xd709)
		rng := rand.New(ref)
		for j, n := range []int{1, 1024, 1027, 32768, 65539, 131073, 19} {
			rate := []float64{.1, .5, math.Nextafter(.5, 1), .9, .37, math.Nextafter(1, 0), .21}[j]
			mask := tensor.New(dt, tensor.Shape{n})
			fillDropoutMask(mask, d.pcg, rate)
			want := tensor.New(dt, tensor.Shape{1})
			want.SetF64(1/(1-rate), 0)
			for i := range n {
				v := 0.
				if rng.Float64() >= rate {
					v = want.AtF64(0)
				}
				if math.Float64bits(mask.AtF64(i)) != math.Float64bits(v) {
					t.Fatalf("%v call %d draw %d", dt, j, i)
				}
			}
			if *ref != *d.pcg {
				t.Fatalf("%v call %d source mismatch", dt, j)
			}
		}
	}
}

func TestDAREStream(t *testing.T) {
	var base, tuned []*tensor.Tensor
	for i, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		x := tensor.Randn(dt, uint64(44+i), tensor.Shape{257, 137})
		y, err := tensor.Randn(dt, uint64(i), tensor.Shape{137, 257}).Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		x.SetF64(math.Copysign(0, -1), 0, 1)
		y.SetF64(math.NaN(), 0, 2)
		y.SetF64(math.Inf(1), 0, 3)
		base = append(base, x)
		tuned = append(tuned, y)
	}
	for _, rate := range []float64{0, .5, .9, .99} {
		out, err := DARE(base, tuned, rate, 75)
		if err != nil {
			t.Fatal(err)
		}
		ref := rand.New(rand.NewPCG(75, 0xda9e))
		scale := 1 / (1 - rate)
		for i, x := range base {
			want := tensor.New(x.Dtype(), tensor.Shape{1})
			for j := range x.Numel() {
				row, col := j/137, j%137
				v := x.AtF64(row, col)
				var kept float64
				if ref.Float64() >= rate {
					kept = float64((tuned[i].AtF64(row, col) - v) * scale)
				}
				want.SetF64(v+kept, 0)
				if math.Float64bits(out[i].AtF64(row, col)) != math.Float64bits(want.AtF64(0)) {
					t.Fatalf("rate %v tensor %d draw %d", rate, i, j)
				}
			}
		}
	}
}
