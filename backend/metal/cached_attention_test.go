//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestCachedAttentionMatchesDecodeOrder(t *testing.T) {
	device := metal.DeviceName()
	if !strings.HasPrefix(device, "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	requireMetalProfile(t)

	const heads, kvHeads, dk = 4, 2, 64
	const dm, kvDim = heads * dk, kvHeads * dk
	values := func(n int, phase float64) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*0.073+phase) * math.Cos(float64(i/31)*0.017))
		}
		return x
	}

	for _, half := range []bool{false, true} {
		for _, tc := range []struct{ sq, prefix, tiles int }{
			{31, 128, 0}, {32, 127, 0}, {33, 165, 1}, {1031, 130, 2},
		} {
			t.Run(fmt.Sprintf("half%t/rows%d/prefix%d", half, tc.sq, tc.prefix), func(t *testing.T) {
				sq, sk := tc.sq, tc.sq+tc.prefix
				x := values(sq*dm, 0.12)
				q := profileBuffer(t, x)
				// An offset view selects the established decode kernel at the same batch size.
				offsetQ := profileBuffer(t, append([]float32{0}, x...))
				k, v := profileBuffer(t, values(sk*kvDim, 2)), profileBuffer(t, values(sk*kvDim, 16.3))
				if half {
					convert := func(src *metal.DeviceBuffer) *metal.DeviceBuffer {
						dst, err := metal.NewDeviceBufferF16Zeros(sk * kvDim)
						if err != nil {
							t.Fatal(err)
						}
						t.Cleanup(dst.Release)
						r, err := metal.NewRecorder()
						if err != nil {
							t.Fatal(err)
						}
						defer r.Free()
						if err := r.CopyF32ToF16(src, 0, dst, 0, sk*kvDim); err != nil {
							t.Fatal(err)
						}
						if err := r.Finish(); err != nil {
							t.Fatal(err)
						}
						return dst
					}
					k, v = convert(k), convert(v)
				}

				forward := func(r *metal.Recorder, input *metal.DeviceBuffer, offset int) []float32 {
					t.Helper()
					const guard = -1234567
					host := make([]float32, (sq+1)*dm)
					for i := sq * dm; i < len(host); i++ {
						host[i] = guard
					}
					o := profileBuffer(t, host)
					var err error
					if half {
						err = r.MHAF16KVAt(input, k, v, o, offset, sq, sk, dm, heads, kvHeads, dk, 1, 0, 0.125)
					} else {
						err = r.MHAAt(input, k, v, o, offset, sq, sk, dm, heads, kvHeads, dk, 1, 0, 0.125)
					}
					if err != nil {
						t.Fatal(err)
					}
					if err := r.Finish(); err != nil {
						t.Fatal(err)
					}
					if err := o.DownloadF32(host); err != nil {
						t.Fatal(err)
					}
					for j, v := range host[sq*dm:] {
						if v != guard {
							t.Fatalf("wrote past the last query at feature %d", j)
						}
					}
					return host[:sq*dm]
				}
				control, err := metal.NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer control.Free()
				want := forward(control, offsetQ, 1)
				rec, err := metal.NewProfilingRecorder(16)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				got := forward(rec, q, 0)
				if !slices.Equal(want, got) {
					for i, v := range got {
						if v != want[i] {
							t.Fatalf("output %d = %g, decode kernel gives %g", i, v, want[i])
						}
					}
				}
				if tc.tiles > 1 {
					// The next score dispatch must wait for the preceding value dispatch
					// to finish reading the same scratch buffer in a concurrent encoder.
					concurrent, err := metal.NewConcurrentRecorder()
					if err != nil {
						t.Fatal(err)
					}
					defer concurrent.Free()
					if other := forward(concurrent, q, 0); !slices.Equal(want, other) {
						t.Fatal("concurrent recorder changed attention across query tiles")
					}
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				var scores, outputs int
				for _, event := range profile.Events {
					switch event.Label {
					case "mha.cached.scores":
						scores++
					case "mha.cached.values", "mha.f16kv.cached.values":
						outputs++
					}
				}
				if scores != tc.tiles || outputs != tc.tiles {
					t.Fatalf("recorded %d score tiles and %d value tiles, want %d", scores, outputs, tc.tiles)
				}
			})
		}
	}
}

func TestMetalDecode32MatchesReference(t *testing.T) {
	requireMetalProfile(t)

	const heads, kvHeads, dk = 32, 8, 32
	const dm, kvDim, offset = heads * dk, kvHeads * dk, 3
	const guard = -1234567
	for _, tc := range []struct{ queries, keys int }{{1, 11}, {1, 193}, {3, 193}} {
		t.Run(fmt.Sprintf("%dx%d", tc.queries, tc.keys), func(t *testing.T) {
			q := bench.RandF32(tensor.Shape{tc.queries, dm}, 1)
			k := bench.RandF32(tensor.Shape{tc.keys, kvDim}, 2)
			v := bench.RandF32(tensor.Shape{tc.keys, kvDim}, 3)
			attrs := backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: true}
			want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpMHA, []*tensor.Tensor{q, k, v}, attrs)
			if err != nil {
				t.Fatal(err)
			}
			qb := profileBuffer(t, append(make([]float32, offset), q.Storage().F32()...))
			kb, vb := profileBuffer(t, k.Storage().F32()), profileBuffer(t, v.Storage().F32())
			output := make([]float32, q.Numel()+1)
			output[q.Numel()] = guard
			ob := profileBuffer(t, output)

			rec, err := metal.NewProfilingRecorder(4)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.MHAAt(qb, kb, vb, ob, offset, tc.queries, tc.keys, dm, heads, kvHeads, dk, 1, 0, float32(1/math.Sqrt(dk))); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == "mha.decode32"
			}) {
				t.Fatalf("missing 32-wide attention dispatch: %v", profile.Events)
			}
			if err := ob.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i, value := range want[0].Storage().F32() {
				if delta := math.Abs(float64(output[i] - value)); !(delta <= 2e-5) {
					t.Fatalf("value %d: Metal %g, CPU %g", i, output[i], value)
				}
			}
			if output[q.Numel()] != guard {
				t.Fatal("attention wrote past the output")
			}
		})
	}
}
