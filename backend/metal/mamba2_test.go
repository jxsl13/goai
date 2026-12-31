//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
)

func TestMetalMamba2ChunkMixer(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const rows, heads, width, groups, taps, n = 5, 2, 64, 2, 4, 128
	const inner = heads * width
	const conv = inner + 2*groups*n
	const packed = inner + conv + heads
	const eps = 1e-5
	data := func(count, seed int) []float32 {
		x := make([]float32, count)
		for i := range x {
			x[i] = float32((i*73+seed*19+i/127)%173-86) / 512
		}
		return x
	}
	projected, filter, bias := data(rows*packed, 1), data(taps*conv, 2), data(conv, 3)
	history, state := data((taps-1)*conv, 4), data(heads*n*width, 5)
	decay, skip, deltaBias := []float32{-1.3, -0.75}, []float32{0.9, 1.05}, []float32{0.1, -0.3}
	gain := data(inner, 6)
	for i := range gain {
		gain[i] += 0.9
	}
	var savedState, savedHistory []float32
	wantState := slices.Clone(state)
	wantHistory := slices.Clone(history)
	want := make([]float32, rows*inner)
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	for row := 0; row < rows; row++ {
		p := projected[row*packed:][:packed]
		raw := p[inner : inner+conv]
		xc := make([]float64, conv)
		for c := range raw {
			s := float64(bias[c])
			for j := 0; j < taps-1; j++ {
				s += float64(wantHistory[j*conv+c]) * float64(filter[c*taps+j])
			}
			s += float64(raw[c]) * float64(filter[c*taps+taps-1])
			xc[c] = silu(s)
		}
		copy(wantHistory, wantHistory[conv:])
		copy(wantHistory[(taps-2)*conv:], raw)
		var gated [inner]float64
		for h := 0; h < heads; h++ {
			dt := math.Log1p(math.Exp(float64(p[inner+conv+h]) + float64(deltaBias[h])))
			a := math.Exp(dt * float64(decay[h]))
			group := h / (heads / groups)
			b, c := inner+group*n, inner+(groups+group)*n
			for j := 0; j < width; j++ {
				feature := h*width + j
				x := xc[feature]
				y := float64(skip[h]) * x
				for s := 0; s < n; s++ {
					at := (h*n+s)*width + j
					next := a*float64(wantState[at]) + xc[b+s]*dt*x
					wantState[at] = float32(next)
					y += xc[c+s] * next
				}
				gated[feature] = y * silu(float64(p[feature]))
			}
		}
		if row == 1 {
			savedState, savedHistory = slices.Clone(wantState), slices.Clone(wantHistory)
		}
		const size = inner / groups
		for g := 0; g < groups; g++ {
			start, end := g*size, (g+1)*size
			squares := 0.0
			for _, v := range gated[start:end] {
				squares += v * v
			}
			inv := 1 / math.Sqrt(squares/size+eps)
			for i := start; i < end; i++ {
				want[row*inner+i] = float32(gated[i] * inv * float64(gain[i]))
			}
		}
	}

	dev := metal.Backend{}
	for _, chunks := range [][]int{{rows}, {2, 1, 2}} {
		t.Run(fmt.Sprint(chunks), func(t *testing.T) {
			h0, h1 := profileBuffer(t, history), profileBuffer(t, make([]float32, len(history)))
			st := profileBuffer(t, state)
			common := gpudecode.Mamba2Buffers{Filter: profileBuffer(t, filter), Bias: profileBuffer(t, bias),
				Decay: profileBuffer(t, decay), Skip: profileBuffer(t, skip), DeltaBias: profileBuffer(t, deltaBias),
				Gain: profileBuffer(t, gain), State: st}
			got := make([]float32, len(want))
			pos := 0
			for _, chunk := range chunks {
				out := profileBuffer(t, make([]float32, chunk*inner))
				rec, err := dev.NewDecodeRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				mix := rec.(gpudecode.Mamba2Mixer)
				args := common
				args.Projected = profileBuffer(t, projected[pos*packed:(pos+chunk)*packed])
				args.History, args.NextHistory, args.Output = h0, h1, out
				shape := gpudecode.Mamba2Geometry{Rows: chunk, Heads: heads, HeadWidth: width,
					Groups: groups, Taps: taps, Epsilon: eps}
				var checkpoint *metal.DeviceBuffer
				const guard = 4
				saved := make([]float32, guard+len(state)+len(history)+guard)
				if pos == 0 {
					checkpoint = profileBuffer(t, saved)
					capture := rec.(interface {
						Mamba2MixCheckpoint(gpudecode.Mamba2Buffers, gpudecode.Mamba2Geometry, gpudecode.Buffer, int, int) error
					})
					for _, bad := range [][2]int{{-1, 2}, {2*guard + 1, 2}, {guard, 0}, {guard, chunk + 1}} {
						if err := capture.Mamba2MixCheckpoint(args, shape, checkpoint, bad[0], bad[1]); err == nil {
							t.Fatalf("accepted invalid checkpoint %v", bad)
						}
					}
					if err := capture.Mamba2MixCheckpoint(args, shape, checkpoint, guard, 2); err != nil {
						t.Fatal(err)
					}
				} else if err := mix.Mamba2Mix(args, shape); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				if checkpoint != nil {
					if err := checkpoint.DownloadF32(saved); err != nil {
						t.Fatal(err)
					}
					for i, v := range saved {
						var ref float32
						if j := i - guard; j >= 0 && j < len(state) {
							ref = savedState[j]
						} else if j >= len(state) && j < len(state)+len(history) {
							ref = savedHistory[j-len(state)]
						}
						if !(math.Abs(float64(v-ref)) <= 2e-6) {
							t.Fatalf("checkpoint[%d]=%g, want %g", i, v, ref)
						}
					}
				}
				if err := out.DownloadF32(got[pos*inner : (pos+chunk)*inner]); err != nil {
					t.Fatal(err)
				}
				h0, h1 = h1, h0
				pos += chunk
			}
			check := func(name string, got, want []float32, tol float64) {
				t.Helper()
				for i, v := range want {
					if delta := math.Abs(float64(v - got[i])); !(delta <= tol) {
						t.Fatalf("%s[%d]=%g, CPU=%g", name, i, got[i], v)
					}
				}
			}
			check("output", got, want, 2e-5)
			gotHistory, gotState := make([]float32, len(history)), make([]float32, len(state))
			if err := h0.DownloadF32(gotHistory); err != nil {
				t.Fatal(err)
			}
			if err := st.DownloadF32(gotState); err != nil {
				t.Fatal(err)
			}
			check("history", gotHistory, wantHistory, 0)
			check("state", gotState, wantState, 2e-6)
		})
	}
}
