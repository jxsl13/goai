//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
)

// Long compact caches cross the 16 MiB score limit at a different key count
// for each append length. Give the boundary keys distinct weights and values
// so a slice that drops earlier keys or exposes future keys changes the output.
func TestMetalShortLatentScoreTiles(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro compact latent prefill")
	}
	const heads = 16
	const rank = 512
	const rope = 64
	const width = rank + rope
	const scoreLimit = 16 << 20
	type shape struct{ rows, keys int }
	cases := []shape{{1, 65537}, {8, 49160}, {8, 65537}, {8, 131073}, {1, 262145}}
	const maxKeys = 262145
	for n := 2; n <= 8; n++ {
		limit := scoreLimit / (4 * heads * n)
		for _, k := range []int{limit, limit + 1} {
			cases = append(cases, shape{n, k})
		}
	}
	logits := make([]int, maxKeys)
	values := make([]float32, maxKeys)
	for i := range logits {
		logits[i] = i % 3
		values[i] = float32(i*19%23-11) / 16
	}
	for _, tc := range cases {
		for i := tc.keys - tc.rows; i < tc.keys; i++ {
			logits[i] = 9 + i%3
			values[i] = float32(i%7 - 3)
		}
	}
	// Populate three columns in place to keep even the largest cache in F16.
	cache, err := metal.NewDeviceBufferF16Zeros(maxKeys * width)
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Release()
	negative, features := make([]float32, maxKeys), make([]float32, maxKeys)
	for i, v := range values {
		negative[i] = -v
		features[i] = float32(logits[i])
	}
	initRec, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer initRec.Free()
	for _, c := range []struct {
		offset int
		values []float32
	}{{0, values}, {rank - 1, negative}, {rank, features}} {
		if err := initRec.Copy2DF32ToF16(profileBuffer(t, c.values), 0, 1, cache, c.offset, width, maxKeys, 1); err != nil {
			t.Fatal(err)
		}
	}
	if err := initRec.Finish(); err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%dx%d", tc.rows, tc.keys), func(t *testing.T) {
			query := make([]float32, tc.rows*heads*width)
			for j := range tc.rows * heads {
				query[j*width+rank] = .75 + float32(j%5)/8
			}
			const guard = 314.25
			got := make([]float32, tc.rows*heads*rank+1)
			got[len(got)-1] = guard
			out := profileBuffer(t, got)
			var prof backend.RecorderProfile
			rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(32, &prof)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.(latentAttention).AttendMLALatents(profileBuffer(t, query), cache, out, tc.rows, tc.keys, heads, rank, rope, 1); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			capRows := scoreLimit / (4 * heads * tc.keys)
			if capRows == 0 {
				if len(prof.Events) != 1 || prof.Events[0].Label != "mha.rect" {
					t.Fatalf("expected ordinary bounded fallback, got %+v", prof.Events)
				}
			} else {
				tiles := (tc.rows + capRows - 1) / capRows
				if len(prof.Events) != 3*tiles {
					t.Fatalf("got %d dispatches, want %d", len(prof.Events), 3*tiles)
				}
				for i, e := range prof.Events {
					want := [3]string{"mha.rect.scores.16x16", "mha.rect.split", "mha.rect.merge"}[i%3]
					if e.Label != want {
						t.Fatalf("dispatch %d = %q, want %q", i, e.Label, want)
					}
				}
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			var count [12]int
			var total [12]float64
			add := func(i int) { g := logits[i]; count[g]++; total[g] += float64(values[i]) }
			prefix := tc.keys - tc.rows
			for i := range prefix {
				add(i)
			}
			for r := range tc.rows {
				add(prefix + r)
				for h := range heads {
					row := r*heads + h
					var den, num float64
					for g, n := range count {
						w := math.Exp(float64(g) * float64(query[row*width+rank]))
						den += float64(n) * w
						num += total[g] * w
					}
					want := num / den
					y := got[row*rank:][:rank]
					if !(math.Abs(float64(y[0])-want) < 2e-5) || y[rank-1] != -y[0] {
						t.Fatalf("row %d head %d value=(%g,%g), want ±%g", r, h, y[0], y[rank-1], want)
					}
					for _, v := range y[1 : rank-1] {
						if v != 0 {
							t.Fatalf("row %d head %d unexpected channel %g", r, h, v)
						}
					}
				}
			}
			if got[len(got)-1] != guard {
				t.Fatal("overwrote output guard")
			}
		})
	}
}
