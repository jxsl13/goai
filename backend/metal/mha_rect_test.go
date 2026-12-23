//go:build darwin && cgo

package metal_test

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestMetalRectangularAttention(t *testing.T) {
	skipNoGPU(t)
	const heads, kvHeads = 4, 2
	for _, tc := range []struct {
		sq, sk, dqk, dv, window int
		causal                  bool
	}{
		{1, 17, 192, 128, 0, true},
		{3, 137, 192, 128, 0, true},
		{3, 131, 21, 129, 35, true},
		{3, 131, 21, 129, 35, false},
	} {
		t.Run(fmt.Sprintf("%dx%d/%dx%d/window%d/causal%t", tc.sq, tc.sk, tc.dqk, tc.dv, tc.window, tc.causal), func(t *testing.T) {
			q := bench.RandF32(tensor.Shape{tc.sq, heads * tc.dqk}, 13)
			k := bench.RandF32(tensor.Shape{tc.sk, kvHeads * tc.dqk}, 17)
			v := bench.RandF32(tensor.Shape{tc.sk, kvHeads * tc.dv}, 23)
			width := max(tc.dqk, tc.dv)
			// Padding each head produces the same dot products in the square CPU reference.
			pad := func(src *tensor.Tensor, count, headWidth int) *tensor.Tensor {
				rows := src.Shape()[0]
				dst := tensor.New(tensor.F32, tensor.Shape{rows, count * width})
				for i := range rows * count {
					copy(dst.Storage().F32()[i*width:][:headWidth], src.Storage().F32()[i*headWidth:][:headWidth])
				}
				return dst
			}
			scale := float32(1 / math.Sqrt(float64(tc.dqk)))
			attrs := backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: tc.causal, Window: tc.window, Scale: float64(scale) * math.Sqrt(float64(width))}
			want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpMHA,
				[]*tensor.Tensor{pad(q, heads, tc.dqk), pad(k, kvHeads, tc.dqk), pad(v, kvHeads, tc.dv)}, attrs)
			if err != nil {
				t.Fatal(err)
			}
			qb, kb := profileBuffer(t, q.Storage().F32()), profileBuffer(t, k.Storage().F32())
			vb := profileBuffer(t, v.Storage().F32())
			const guard = -1234567
			output := make([]float32, tc.sq*heads*tc.dv+1)
			output[len(output)-1] = guard
			ob := profileBuffer(t, output)

			rec, err := metal.NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			causal := 0
			if tc.causal {
				causal = 1
			}
			if err := rec.MHARect(qb, kb, vb, ob, tc.sq, tc.sk, heads, kvHeads, tc.dqk, tc.dv, causal, tc.window, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := ob.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i := range tc.sq * heads {
				for j, value := range want[0].Storage().F32()[i*width:][:tc.dv] {
					if got := output[i*tc.dv+j]; !(math.Abs(float64(got-value)) <= 2e-5) {
						t.Fatalf("head row %d component %d: Metal %g, CPU %g", i, j, got, value)
					}
				}
			}
			if output[len(output)-1] != guard {
				t.Fatal("rectangular attention wrote past its output")
			}
		})
	}
}

// DeepSeek's reconstructed cache gives every head a 192-feature key and
// a 128-feature value. Exercise causal masks, output strides and partial tiles.
func TestMetalReconstructedCausalPrefill(t *testing.T) {
	skipNoGPU(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires the M2 Pro rectangular prefill specialization")
	}
	t.Cleanup(func() { metal.SetFlashMM(true) })
	t.Run("F32", func(t *testing.T) { checkReconstructedPrefill(t, false) })
	t.Run("F16", func(t *testing.T) { checkReconstructedPrefill(t, true) })
}

func checkReconstructedPrefill(t *testing.T, halfKV bool) {
	t.Helper()
	cacheBuffer := profileBuffer
	if halfKV {
		cacheBuffer = latentHalfCache
	}
	const heads, keyDim, valueDim = 16, 192, 128
	const scale = 1.0 / 24
	for _, shape := range [][2]int{{31, 512}, {32, 255}, {32, 256}, {64, 256}, {65, 259}, {129, 1024},
		{320, 4096}, {321, 4095}, {321, 4096}, {511, 6143}, {1, 1024}, {1, 1025}, {2, 2050}, {1, 4096}, {1, 4097}, {2, 4098}, {7, 24583}, {7, 2055}, {8, 1031}, {8, 1032}, {31, 6175}, {32, 6176}, {33, 6177}, {48, 1071}, {48, 1072}, {63, 6207}, {64, 6208}} {
		rows, keys := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", rows, keys), func(t *testing.T) {
			q := profileBuffer(t, bench.RandF32(tensor.Shape{rows, heads * keyDim}, 7).Storage().F32())
			k := cacheBuffer(t, bench.RandF32(tensor.Shape{keys, heads * keyDim}, 13).Storage().F32())
			v := cacheBuffer(t, bench.RandF32(tensor.Shape{keys, heads * valueDim}, 29).Storage().F32())
			const guard = -1234567
			want := make([]float32, rows*heads*valueDim+1)
			want[len(want)-1] = guard
			got := slices.Clone(want)
			for _, fast := range []bool{false, true} {
				metal.SetFlashMM(fast)
				output := want
				if fast {
					output = got
				}
				dst := profileBuffer(t, output)
				var r *metal.Recorder
				var err error
				profile := fast && metal.RecorderProfilingAvailable()
				if profile {
					r, err = metal.NewProfilingRecorder(8)
				} else {
					r, err = metal.NewRecorder()
				}
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				if err := r.MHARect(q, k, v, dst, rows, keys, heads, heads, keyDim, valueDim, 1, 0, scale); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				if profile {
					trace, err := r.Profile()
					if err != nil {
						t.Fatal(err)
					}
					want := "mha.rect"
					if halfKV && rows > 320 && rows <= 512 && keys >= 4096 {
						want = "mha.rect.prefill.f16"
					} else if halfKV && rows <= 8 && keys-rows >= 4096 {
						want = "mha.rect.short"
					} else if rows >= 8 && rows <= 32 && keys-rows >= 1024 {
						want = "mha.rect.flash_mm.split"
					} else if rows >= 32 && keys >= 256 {
						want = "mha.rect.flash_mm"
						if halfKV {
							want = "mha.f16kv.flash_mm"
						}
					}
					if !slices.ContainsFunc(trace.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == want }) {
						t.Fatalf("rows %d keys %d: want %s, got %v", rows, keys, want, trace.Events)
					}
				}
				if err := dst.DownloadF32(output); err != nil {
					t.Fatal(err)
				}
			}
			if got[len(got)-1] != guard {
				t.Fatal("rectangular prefill overwrote output guard")
			}
			for i, x := range got[:len(got)-1] {
				if !(math.Abs(float64(x-want[i])) <= 2e-5) {
					t.Fatalf("value %d: got %g, want %g", i, x, want[i])
				}
			}
		})
	}
}

type latentAttention interface {
	AttendMLALatents(q, cache, out gpudecode.Buffer, sq, sk, heads, rank, rope int, scale float32) error
}

func latentHalfCache(t testing.TB, data []float32) *metal.DeviceBuffer {
	t.Helper()
	cache, err := metal.NewDeviceBufferF16Zeros(len(data))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(cache.Release)
	rec, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.CopyF32ToF16(profileBuffer(t, data), 0, cache, 0, len(data)); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	return cache
}

func TestMetalSharedCacheAttention(t *testing.T) {
	requireMetalProfile(t)
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires Apple M2 matrix units")
	}
	var profile backend.RecorderProfile
	rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(64, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	shared := rec.(latentAttention)

	// Decode and prefill use the same command buffer and reuse the score scratch.
	var checks []func()
	for _, tc := range []struct {
		sq, sk, heads, rank, rope int
		half                      bool
	}{
		{1, 1024, 16, 512, 64, false},
		{3, 137, 3, 256, 24, false},
		{1, 1024, 16, 512, 64, true},
		{33, 79, 3, 144, 32, false},
		{53, 5001, 16, 136, 8, true},
		// Decode at a real DeepSeek width: three score-row blocks and a short last key chunk.
		{3, 6700, 16, 512, 64, true},
		{8, 700, 16, 512, 64, false},
		// A short final key tile and a causal boundary between queries.
		{2, 129, 16, 512, 64, true},
	} {
		width := tc.rank + tc.rope
		queries := bench.RandF32(tensor.Shape{tc.sq, tc.heads * width}, 13)
		cache := bench.RandF32(tensor.Shape{tc.sk, width}, 17)
		var cacheBuffer *metal.DeviceBuffer
		if tc.half {
			cacheBuffer = latentHalfCache(t, cache.Storage().F32())
			cache = cache.Cast(tensor.F16).Cast(tensor.F32)
		} else {
			cacheBuffer = profileBuffer(t, cache.Storage().F32())
		}
		values := tensor.New(tensor.F32, tensor.Shape{tc.sk, width})
		for i := range tc.sk {
			copy(values.Storage().F32()[i*width:][:tc.rank], cache.Storage().F32()[i*width:][:tc.rank])
		}
		want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpMHA,
			[]*tensor.Tensor{queries, cache, values},
			backend.AttnAttrs{Heads: tc.heads, KVHeads: 1, Causal: true})
		if err != nil {
			t.Fatal(err)
		}
		const guard = -1234567
		output := make([]float32, tc.sq*tc.heads*tc.rank+1)
		output[len(output)-1] = guard
		out := profileBuffer(t, output)
		scale := float32(1 / math.Sqrt(float64(width)))
		if err := shared.AttendMLALatents(profileBuffer(t, queries.Storage().F32()),
			cacheBuffer, out, tc.sq, tc.sk, tc.heads, tc.rank, tc.rope, scale); err != nil {
			t.Fatal(err)
		}
		checks = append(checks, func() {
			if err := out.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i := range tc.sq * tc.heads {
				for j, value := range want[0].Storage().F32()[i*width:][:tc.rank] {
					if got := output[i*tc.rank+j]; !(math.Abs(float64(got-value)) <= 2e-5) {
						t.Fatalf("shape %+v, head row %d component %d: Metal %g, CPU %g", tc, i, j, got, value)
					}
				}
			}
			if output[len(output)-1] != guard {
				t.Fatal("shared-cache attention wrote past its output")
			}
		})
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	var scores, softmax, split, merge, grouped int
	for _, event := range profile.Events {
		switch event.Label {
		case "mha.rect.scores":
			scores++
		case "mha.rect.scores.16x16":
			grouped++
		case "mha.rect.softmax":
			softmax++
		case "mha.rect.split":
			split++
		case "mha.rect.merge":
			merge++
		}
	}
	// Three of the six decode calls use the 16-head half cache on M2 Pro.
	// The three prefill tiles each run two MPS products.
	if metal.DeviceName() == "Apple M2 Pro" && grouped != 3 {
		t.Fatalf("got %d grouped score dispatches, want 3", grouped)
	}
	scores += grouped
	if scores != 6 || softmax != 3 || profile.OmittedMPS != 6 || split != 6 || merge != 6 || profile.OmittedOverflow != 0 {
		t.Fatalf("unexpected shared-cache dispatches: %d scores, %d softmax, %d MPS, %d split, %d merge",
			scores, softmax, profile.OmittedMPS, split, merge)
	}
	for _, check := range checks {
		check()
	}
}

type selectableLatentAttention interface {
	AttendMLALatentsWithOptions(q, cache, out gpudecode.Buffer, sq, sk, heads, rank, rope int, scale float32, fast bool, scores gpudecode.Buffer) error
}

// Each appended key has the same score and value. The prefix is zero,
// so every causal output has a closed form, including across score tiles.
func TestMetalLatentPrefillTiles(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro latent prefill")
	}
	const heads, rank, rope = 16, 512, 64
	const width = rank + rope
	for _, tc := range []struct {
		rows, keys, tiles int
		fastCached        bool
	}{
		// Eight unrolled loads per lane cover 256 keys. Exercise both
		// sides of the boundary with a different causal end per query.
		{33, 33, 2, false},
		{96, 96, 2, false},
		{127, 127, 2, false},
		{128, 128, 1, false},
		{32, 255, 1, true},
		{32, 257, 1, true},
		{33, 257, 2, true},
		{9, 511, 1, true},
		{9, 512, 1, true},
		{31, 16415, 3, true},
		{129, 512, 2, true},
		{65, 6144, 3, true},
		{129, 513, 2, false}, // first visible extent above the short-tail path
		{525, 624, 5, false}, // 512 new rows at position 99 plus 13 padding rows
		{512, 611, 4, false}, // unpadded append from the same position
		{512, 624, 4, false}, // aligned prefix and query tiles
		{32, 8704, 2, false},
		{33, 16353, 3, false}, // two aligned value products and one uneven tail
		{48, 16384, 3, false},
		{33, 16384, 3, true},
		{33, 16385, 3, true},
		{32, 32768, 4, true},
		{33, 32769, 33, true},
		{9, 65537, 33, true},
		{31, 34815, 5, false},
		{31, 34816, 5, false},
		{31, 34817, 5, false},
		{31, 40959, 6, false},
		{31, 40960, 6, false},
		{31, 40961, 6, false},
		{31, 49151, 7, false},
		{31, 49152, 7, false},
		{31, 49153, 7, false},
	} {
		t.Run(fmt.Sprintf("%dx%d", tc.rows, tc.keys), func(t *testing.T) {
			prefix := tc.keys - tc.rows
			data := make([]float32, tc.keys*width)
			for i := prefix; i < tc.keys; i++ {
				for col := range rank {
					data[i*width+col] = float32(col - rank/2)
				}
				data[i*width+rank] = 1
			}
			cache := latentHalfCache(t, data)
			q := make([]float32, tc.rows*heads*width)
			for i := range tc.rows * heads {
				q[i*width+rank] = float32(i%3 - 1)
			}
			got := make([]float32, tc.rows*heads*rank+1)
			const guard = -12345
			got[len(got)-1] = guard
			out := profileBuffer(t, got)
			var profile backend.RecorderProfile
			rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(max(32, tc.tiles), &profile)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.(selectableLatentAttention).AttendMLALatentsWithOptions(profileBuffer(t, q), cache, out, tc.rows, tc.keys, heads, rank, rope, 1, tc.fastCached, nil); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if tc.rows < 32 && tc.keys < 512 {
				want := []string{"mha.rect.ordered.scores", "mha.rect.ordered.softmax", "mha.rect.ordered.values"}
				if len(profile.Events) != len(want) || profile.OmittedMPS != 0 {
					t.Fatalf("short prompt used unexpected dispatches: %+v", profile)
				}
				for i, label := range want {
					if profile.Events[i].Label != label {
						t.Fatalf("dispatch %d = %s, want %s", i, profile.Events[i].Label, label)
					}
				}
			} else if tc.keys <= 512 && tc.tiles == 2 {
				want := []string{"mha.rect.softmax", "mha.rect.scores.32x32", "mha.rect.softmax", "mha.rect.values.16x32"}
				if len(profile.Events) != len(want) || profile.OmittedMPS != 2 {
					t.Fatalf("unexpected full tile and tail: %+v", profile)
				}
				for i, label := range want {
					if profile.Events[i].Label != label {
						t.Fatalf("dispatch %d = %s, want %s", i, profile.Events[i].Label, label)
					}
				}
			} else if tc.keys >= 34816 && !tc.fastCached {
				if len(profile.Events) != 3*tc.tiles || profile.OmittedMPS != 0 {
					t.Fatalf("unexpected long score/value dispatches: %+v", profile)
				}
				for i := range tc.tiles {
					if profile.Events[3*i].Label != "mha.rect.scores.32x32" || profile.Events[3*i+2].Label != "mha.rect.values.16x32" {
						t.Fatalf("missing score or value kernel: %+v", profile.Events)
					}
				}
			} else if tc.keys > 512 && tc.keys <= 32768 {
				// The rows and visible key counts in these fixtures determine
				// which tiles use the native value product.
				nativeTiles := tc.tiles
				switch {
				case tc.rows == 48 && tc.keys == 16384, tc.rows == 512 && tc.keys == 624:
					nativeTiles = 0
				case tc.keys == 16353, tc.keys == 513, tc.rows == 525 && tc.keys == 624, tc.rows == 65 && tc.keys == 6144:
					nativeTiles = 1
				}
				native := 0
				for _, event := range profile.Events {
					if event.Label == "mha.rect.values.16x32" {
						native++
					}
				}
				if native != nativeTiles || len(profile.Events) != tc.tiles+nativeTiles || profile.OmittedMPS != 2*tc.tiles-nativeTiles {
					t.Fatalf("got %d native value products, want %d: %+v", native, nativeTiles, profile)
				}
			} else if len(profile.Events) != tc.tiles || profile.OmittedMPS != 2*tc.tiles {
				t.Fatalf("got %d events and %d MPS products for %d tiles", len(profile.Events), profile.OmittedMPS, tc.tiles)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for i := range tc.rows * heads {
				mass := float64(i/heads+1) * math.Exp(float64(q[i*width+rank]))
				fraction := mass / (float64(prefix) + mass)
				for col, value := range got[i*rank:][:rank] {
					want := float64(col-rank/2) * fraction
					if !(math.Abs(float64(value)-want) <= 2e-5*max(1, math.Abs(want))) {
						t.Fatalf("head row %d, channel %d: got %g, want %g", i, col, value, want)
					}
				}
			}
			if got[len(got)-1] != guard {
				t.Fatal("attention overwrote guard")
			}
		})
	}
}

// A caller-owned score buffer changes only how many query rows fit.
func TestMetalLatentWideScoreTile(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro compact latent prefill")
	}
	for _, shape := range [][3]int{
		{16, 16400, 16}, {65, 24576, 19}, {65, 24576, 20}, {127, 32768, 32},
		{33, 32769, 32}, {32, 34815, 32}, {32, 34816, 32}, {32, 40959, 32}, {31, 40961, 12}, {31, 49183, 31}, {9, 65536, 9}, {32, 49152, 7}, {33, 49153, 8}, {31, 49183, 15}, {65, 65536, 23}} {
		rows, keys, capacity := shape[0], shape[1], shape[2]
		t.Run(fmt.Sprintf("%dx%d/tile%d", rows, keys, capacity), func(t *testing.T) {
			const heads, rank, rope = 16, 512, 64
			const width = rank + rope
			q := profileBuffer(t, bench.RandF32(tensor.Shape{rows, heads * width}, 13).Storage().F32())
			cache := latentHalfCache(t, bench.RandF32(tensor.Shape{keys, width}, 17).Storage().F32())
			output := make([]float32, rows*heads*rank)
			out := profileBuffer(t, output)
			weights, err := (metal.Backend{}).NewDecodeF32Zeros(capacity * heads * keys)
			if err != nil {
				t.Fatal(err)
			}
			defer weights.Release()
			var ordinary []float32
			for _, wide := range []bool{false, true} {
				var scratch gpudecode.Buffer
				if wide {
					// Reused score/output buffers may contain nonfinite values.
					// A finite history must overwrite them on this tile.
					poison := bytes.Repeat([]byte{0xff}, 64<<10)
					size := capacity * heads * keys * 4
					for offset := 0; offset < size; offset += len(poison) {
						if err := weights.(*metal.DeviceBuffer).UploadBytesRange(offset, poison[:min(len(poison), size-offset)]); err != nil {
							t.Fatal(err)
						}
					}
					for i := range output {
						output[i] = float32(math.NaN())
					}
					if err := out.UploadF32(output); err != nil {
						t.Fatal(err)
					}
					scratch = weights
				}
				var prof backend.RecorderProfile
				rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(rows, &prof)
				if err != nil {
					t.Fatal(err)
				}
				err = rec.(selectableLatentAttention).AttendMLALatentsWithOptions(q, cache, out, rows, keys, heads, rank, rope, 1.0/24, false, scratch)
				if err == nil {
					err = rec.Finish()
				}
				rec.Free()
				if err != nil {
					t.Fatal(err)
				}
				if err := out.DownloadF32(output); err != nil {
					t.Fatal(err)
				}
				ordinaryRows := (16 << 20) / (4 * heads * keys)
				minimum := 8
				if keys <= 32768 {
					minimum = max(ordinaryRows+1, min(rows, 32, 2*ordinaryRows))
				}
				useWide := wide && capacity >= minimum
				tile := ordinaryRows
				if useWide {
					tile = min(capacity, 32)
				}
				var labels []string
				mps := 0
				for first := 0; first < rows; first += tile {
					count := min(tile, rows-first)
					if useWide || keys >= 34816 {
						labels = append(labels, "mha.rect.scores.32x32")
					} else {
						mps++
					}
					if useWide {
						labels = append(labels, "mha.rect.softmax.wide")
					} else {
						labels = append(labels, "mha.rect.softmax")
					}
					visible := keys - rows + first + count
					if keys >= 34816 || keys <= 32768 && (count%16 != 0 || visible%16 != 0) {
						labels = append(labels, "mha.rect.values.16x32")
					} else {
						mps++
					}
				}
				if len(prof.Events) != len(labels) || prof.OmittedMPS != mps {
					t.Fatalf("unexpected dispatches: %+v", prof)
				}
				for i, event := range prof.Events {
					if event.Label != labels[i] {
						t.Fatalf("dispatch %d = %s, expected %s", i, event.Label, labels[i])
					}
				}
				if !wide {
					ordinary = slices.Clone(output)
					continue
				}
				for i, v := range output {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(ordinary[i]) {
						t.Fatalf("wide output %d = %g, ordinary %g", i, v, ordinary[i])
					}
				}
			}
		})
	}
}

// Changing the block maximum must rescale both the accumulated probability
// mass and its value vector. The last three keys are masked for early queries.
func TestMetalLatentBlockSoftmax(t *testing.T) {
	skipNoGPU(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro compact latent prefill")
	}
	const rows, keys, heads, rank, rope = 33, 32771, 16, 512, 64
	const width = rank + rope
	cache := make([]float32, keys*width)
	for key := range keys {
		value := float32(key/2048%7 - 3)
		score := float32(key/2048%3-1) * 12
		if key >= 32768 {
			value, score = 6, 24
		}
		cache[key*width], cache[key*width+rank-1], cache[key*width+rank] = value, -value, score
	}
	query := make([]float32, rows*heads*width)
	for row := range rows * heads {
		query[row*width+rank] = float32(row%3 - 1)
	}
	output := make([]float32, rows*heads*rank+1)
	for i := range output {
		output[i] = float32(math.NaN())
	}
	out := profileBuffer(t, output)
	r, err := (metal.Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.(selectableLatentAttention).AttendMLALatentsWithOptions(profileBuffer(t, query), latentHalfCache(t, cache), out,
		rows, keys, heads, rank, rope, 1, true, nil); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := out.DownloadF32(output); err != nil {
		t.Fatal(err)
	}
	for sign := -1; sign <= 1; sign++ {
		var mass, weighted float64
		for key := range keys {
			weight := math.Exp(float64(sign) * float64(cache[key*width+rank]))
			mass += weight
			weighted += weight * float64(cache[key*width])
			token := key - (keys - rows)
			if token < 0 {
				continue
			}
			for h := range heads {
				row := token*heads + h
				if row%3-1 != sign {
					continue
				}
				y := output[row*rank:][:rank]
				if !(math.Abs(float64(y[0])-weighted/mass) < 2e-5) || y[rank-1] != -y[0] || y[1] != 0 {
					t.Fatalf("row %d: got [%g, %g, ..., %g], want first value %g", row, y[0], y[1], y[rank-1], weighted/mass)
				}
			}
		}
	}
	if !math.IsNaN(float64(output[len(output)-1])) {
		t.Fatal("latent attention overwrote its output guard")
	}
}

// Force both products to use the same score storage. Even when beta is
// zero, scaled MPS products can propagate NaNs from the previous result.
func TestMetalLatentScoreOverwrite(t *testing.T) {
	skipNoGPU(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro latent prefill")
	}
	const rows, keys, heads, rank, rope = 32, 448, 16, 512, 64
	const width = rank + rope
	data := make([]float32, keys*width)
	data[0] = 2
	cache := latentHalfCache(t, data)
	rec, err := (metal.Backend{}).NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	record := func(value float32) *metal.DeviceBuffer {
		t.Helper()
		q := make([]float32, rows*heads*width)
		for i := range rows * heads {
			q[i*width] = value
		}
		out := profileBuffer(t, make([]float32, rows*heads*rank))
		if err := rec.(latentAttention).AttendMLALatents(profileBuffer(t, q), cache, out, rows, keys, heads, rank, rope, 1.0/24); err != nil {
			t.Fatal(err)
		}
		return out
	}
	poisoned := record(float32(math.NaN()))
	valid := record(36)
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	values := make([]float32, rows*heads*rank)
	if err := poisoned.DownloadF32(values); err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(values[0])) {
		t.Fatal("first attention did not exercise nonfinite scores")
	}
	if err := valid.DownloadF32(values); err != nil {
		t.Fatal(err)
	}
	for i := range rows * heads {
		// The first key scores 2 * 36 / 24. All other visible keys score zero.
		want := 2 * math.Exp(3) / (math.Exp(3) + float64(keys-rows+i/heads))
		if v := values[i*rank]; !(math.Abs(float64(v)-want) < 1e-5) {
			t.Fatalf("head row %d: got %g, want %g", i, v, want)
		}
	}
}

func TestMetalLatentProjection(t *testing.T) {
	requireMetalProfile(t)
	const rows, heads, rank, width = 2, 3, 513, 128
	latent := bench.RandF32(tensor.Shape{rows * heads, rank}, 13).Storage().F32()
	weights := bench.RandF32(tensor.Shape{heads * rank, width}, 17).Storage().F32()
	const guard = -1234567
	output := make([]float32, rows*heads*width+1)
	output[len(output)-1] = guard
	out := profileBuffer(t, output)
	var profile backend.RecorderProfile
	rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(2, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	project := rec.(interface {
		ProjectMLALatents(latent, weights, out gpudecode.Buffer, rows, heads, rank, width int) error
	})
	if err := project.ProjectMLALatents(profileBuffer(t, latent), profileBuffer(t, weights), out, rows, heads, rank, width); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(metal.DeviceName(), "Apple M2") &&
		(len(profile.Events) != 1 || profile.Events[0].Label != "mla.latent.project.split") {
		t.Fatalf("expected the split projection, got %v", profile.Events)
	}
	if err := out.DownloadF32(output); err != nil {
		t.Fatal(err)
	}
	for row := range rows * heads {
		head := row % heads
		for col := range width {
			var want float64
			for i := range rank {
				want += float64(latent[row*rank+i]) * float64(weights[(head*rank+i)*width+col])
			}
			if got := output[row*width+col]; !(math.Abs(float64(got)-want) <= 2e-5*max(1, math.Abs(want))) {
				t.Fatalf("row %d column %d: Metal %g, CPU %g", row, col, got, want)
			}
		}
	}
	if output[len(output)-1] != guard {
		t.Fatal("latent projection wrote past its output")
	}
}

func TestMetalSymmetricAttention(t *testing.T) {
	skipNoGPU(t)
	// With zero scores, each channel counts visible keys modulo the head width.
	// Include both the rectangular fallback and a partial final flash tile.
	for _, tc := range []struct{ rows, dim, radius int }{
		{13, 64, 3}, {32, 64, 7}, {65, 256, 1}, {129, 256, 32}, {193, 256, 0},
		{320, 256, 256}, {321, 256, 7}, {512, 256, 0}, {513, 256, 256}, {576, 256, 64}, {577, 256, 256},
	} {
		t.Run(fmt.Sprintf("%dx%d/radius%d", tc.rows, tc.dim, tc.radius), func(t *testing.T) {
			const heads = 3
			q := profileBuffer(t, make([]float32, tc.rows*heads*tc.dim))
			k := profileBuffer(t, make([]float32, tc.rows*tc.dim))
			values := make([]float32, tc.rows*tc.dim)
			for i := range tc.rows {
				values[i*tc.dim+i%tc.dim] = 1
			}
			v := profileBuffer(t, values)
			result := make([]float32, tc.rows*heads*tc.dim)
			out := profileBuffer(t, result)
			r, err := (metal.Backend{}).NewDecodeRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			a := r.(interface {
				MHASymmetric(q, k, v, out gpudecode.Buffer, rows, heads, kvHeads, dim, radius int, scale float32) error
			})
			if err := a.MHASymmetric(q, k, v, out, tc.rows, heads, 1, tc.dim, tc.radius, 1); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := out.DownloadF32(result); err != nil {
				t.Fatal(err)
			}
			for i, got := range result {
				row, key := i/(heads*tc.dim), i%tc.dim
				start, end := 0, tc.rows
				if tc.radius > 0 {
					start, end = max(0, row-tc.radius), min(tc.rows, row+tc.radius+1)
				}
				want := 0.0
				for j := key; j < end; j += tc.dim {
					if j >= start {
						want += 1 / float64(end-start)
					}
				}
				if !(math.Abs(float64(got)-want) < 1e-6) {
					t.Fatalf("row=%d key=%d: got %g want %g", row, key, got, want)
				}
			}
		})
	}
}

// BenchmarkMetalMLAAttention measures a complete shared-cache attention call,
// including score generation, normalization, value projection and the wait.
func BenchmarkMetalMLAAttention(b *testing.B) {
	if !metal.Available() {
		b.Skip("Metal unavailable")
	}
	const heads, rank, rope = 16, 512, 64
	const width = rank + rope
	mode := os.Getenv("GOAI_BENCH_MLA_LONG")
	blocked := mode == "1"
	long := blocked || mode == "exact"
	maxKeys := 16416
	rowCounts := []int{1, 9, 16, 31, 64, 512}
	if long {
		maxKeys = 65537
		rowCounts = []int{32, 128}
		if mode == "exact" {
			maxKeys = 131073
			rowCounts = []int{9, 32, 128}
		}
	}
	data := bench.RandF32(tensor.Shape{maxKeys, width}, 17).Storage().F32()
	cache := latentHalfCache(b, data)
	for _, rows := range rowCounts {
		q := profileBuffer(b, bench.RandF32(tensor.Shape{rows, heads * width}, 13).Storage().F32())
		out := profileBuffer(b, make([]float32, rows*heads*rank))
		lengths := []int{600, 2000, 6700, 16000}
		if long {
			lengths = []int{32768, 32769, 34815, 34816, 40959, 40960, 49152, 65536, 65537}
			if mode == "exact" {
				lengths = append(lengths, maxKeys)
			}
		} else if rows >= 9 && rows < 32 {
			lengths = []int{rows, rows + 256, 511, 512}
		} else if rows == 64 {
			lengths = append(lengths, 16416)
		}
		for _, keys := range lengths {
			b.Run(fmt.Sprintf("rows%d/keys%d", rows, keys), func(b *testing.B) {
				acquire := (metal.Backend{}).NewDecodeRecorderPool()
				for b.Loop() {
					rec, err := acquire(false)
					if err != nil {
						b.Fatal(err)
					}
					shared := rec.(selectableLatentAttention)
					err = shared.AttendMLALatentsWithOptions(q, cache, out, rows, keys, heads, rank, rope, 1.0/24, blocked, nil)
					if err == nil {
						err = rec.Finish()
					}
					rec.Free()
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
