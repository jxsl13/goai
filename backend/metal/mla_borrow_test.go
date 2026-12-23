//go:build darwin && cgo

package metal_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestMetalLatentBorrowsRoutedScratch(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires compact DeepSeek prefill on M2 Pro")
	}
	for _, tc := range []struct {
		name                string
		rows, keys, moeRows int
	}{
		{"medium", 32, 32768, 4096},
		{"long", 16, 32769, 2048},
	} {
		t.Run(tc.name, func(t *testing.T) {
			checkBorrowedMLAScores(t, tc.rows, tc.keys, tc.moeRows)
		})
	}
}

func checkBorrowedMLAScores(t *testing.T, rows, keys, moeRows int) {
	t.Helper()
	const heads, rank, rope = 16, 512, 64
	const dim, experts, top = 256, 64, 8
	bank := routeBank64(t, 64)
	dev := metal.Backend{}
	query := profileBuffer(t, bench.RandF32(tensor.Shape{rows, heads * (rank + rope)}, 19).Storage().F32())
	cache := latentHalfCache(t, bench.RandF32(tensor.Shape{keys, rank + rope}, 23).Storage().F32())
	xa := bench.RandF32(tensor.Shape{moeRows, dim}, 29).Storage().F32()
	x := profileBuffer(t, xa)
	logits := profileBuffer(t, bench.RandF32(tensor.Shape{moeRows, experts}, 31).Storage().F32())
	ordinary := profileBuffer(t, make([]float32, rows*heads*rank))
	borrowed := profileBuffer(t, make([]float32, rows*heads*rank))
	dedicated := profileBuffer(t, make([]float32, rows*heads*rank))
	workspace, err := dev.NewDecodeF32Zeros(rows * heads * keys)
	if err != nil {
		t.Fatal(err)
	}
	defer workspace.Release()
	before, after := profileBuffer(t, xa), profileBuffer(t, xa)
	var ownedProfile, isolatedProfile backend.RecorderProfile
	owned, err := dev.NewDecodeProfilingRecorder(64, &ownedProfile)
	if err != nil {
		t.Fatal(err)
	}
	defer owned.Free()
	mix := func(out gpudecode.Buffer) {
		t.Helper()
		if err := owned.(gpudecode.MoERecorder).MoEAdd(x, logits, out, nil, bank, moeRows, top, false, false, 1); err != nil {
			t.Fatal(err)
		}
	}
	attend := func(rec gpudecode.Recorder, out, scores gpudecode.Buffer) {
		t.Helper()
		if err := rec.(selectableLatentAttention).AttendMLALatentsWithOptions(query, cache, out, rows, keys, heads, rank, rope, 1.0/24, false, scores); err != nil {
			t.Fatal(err)
		}
	}
	// Keep the first recorder's scratch live while a second recorder computes
	// the reference. Only the owning command may borrow the routed workspace.
	mix(before)
	isolated, err := dev.NewDecodeProfilingRecorder(16, &isolatedProfile)
	if err != nil {
		t.Fatal(err)
	}
	defer isolated.Free()
	var small gpudecode.Buffer
	if keys == 32768 {
		// The ordinary tile holds eight queries. Fifteen available rows
		// still use that tile, while the 32-row workspace below qualifies.
		small, err = dev.NewDecodeF32Zeros(15 * heads * keys)
		if err != nil {
			t.Fatal(err)
		}
		defer small.Release()
	}
	attend(isolated, ordinary, small)
	if err := isolated.Finish(); err != nil {
		t.Fatal(err)
	}
	// The second projection reuses the same scratch after MPS overwrites it.
	_, initial, _, ok := metal.MemoryBudget()
	attend(owned, borrowed, nil)
	_, allocated, _, _ := metal.MemoryBudget()
	if ok && allocated-initial >= int64(8*heads*keys*4) {
		t.Fatalf("attention allocated %d bytes with live MoE scratch", allocated-initial)
	}
	// A caller-owned workspace that holds more queries stays preferable.
	attend(owned, dedicated, workspace)
	mix(after)
	if err := owned.Finish(); err != nil {
		t.Fatal(err)
	}
	count := func(p backend.RecorderProfile, label string) int {
		n := 0
		for _, e := range p.Events {
			if e.Label == label {
				n++
			}
		}
		return n
	}
	ordinaryTile := (16 << 20) / (heads * keys * 4)
	ordinaryTiles := (rows + ordinaryTile - 1) / ordinaryTile
	borrowedTiles := count(ownedProfile, "mha.rect.softmax.moe")
	if count(isolatedProfile, "mha.rect.softmax") != ordinaryTiles || count(isolatedProfile, "mha.rect.softmax.moe") != 0 || borrowedTiles == 0 || borrowedTiles >= ordinaryTiles || count(ownedProfile, "mha.rect.softmax.wide") != 1 {
		t.Fatalf("unexpected score dispatches in separate and shared recorders: %+v / %+v", isolatedProfile.Events, ownedProfile.Events)
	}
	same := func(a, b *metal.DeviceBuffer, n int) {
		t.Helper()
		aa, bb := make([]float32, n), make([]float32, n)
		if err := a.DownloadF32(aa); err != nil {
			t.Fatal(err)
		}
		if err := b.DownloadF32(bb); err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(aa, bb, func(x, y float32) bool {
			return !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0) && math.Float32bits(x) == math.Float32bits(y)
		}) {
			t.Fatal("scratch reuse changed the result")
		}
	}
	same(ordinary, borrowed, rows*heads*rank)
	same(ordinary, dedicated, rows*heads*rank)
	same(before, after, moeRows*dim)
}
