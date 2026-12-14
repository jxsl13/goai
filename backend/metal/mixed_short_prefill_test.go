//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestMixedShortPrefillPreservesExpandedPath(t *testing.T) {
	device := DeviceName()
	if !strings.HasPrefix(device, "Apple M2") || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Metal profiling")
	}
	SetWeightCacheGB(1)
	t.Cleanup(func() { SetWeightCacheGB(0); SetWeightCacheGB(4) })
	const k, long = 768, 40
	ns := [3]int{512, 24, 16}
	for _, types := range [][3]uint32{{qtQ4_K, qtQ4_K, qtQ6_K}, {qtQ6_K, qtQ6_K, qtQ4_K}} {
		t.Run(fmt.Sprint(types), func(t *testing.T) {
			var weights [3]*ResidentQWeight
			for i, qt := range types {
				w, err := (Backend{}).UploadQuant(mixedQGroupRaw(qt, ns[i], k, 7+11*i), qt, ns[i], k)
				if err != nil {
					t.Fatal(err)
				}
				weights[i] = w.(*ResidentQWeight)
				t.Cleanup(func() { _ = w.Close() })
			}
			g, err := NewResidentQGroup(weights[0], weights[1], weights[2])
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			input := make([]float32, long*k)
			for i := range input {
				input[i] = float32(math.Sin(float64(i)*0.07)) / 1024
			}
			x, err := NewDeviceBufferF32(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			project := func(m int, short bool) []float32 {
				t.Helper()
				const guard = -1234567
				y := make([]float32, (m+1)*g.n)
				for i := range y {
					y[i] = guard
				}
				out, err := NewDeviceBufferF32(y)
				if err != nil {
					t.Fatal(err)
				}
				defer out.Release()
				rec, err := NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResidentGroup(x, g, out, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				direct := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.short.qkv" })
				if direct != short {
					t.Fatalf("rows %d direct=%t, want %t (events %v)", m, direct, short, profile.Events)
				}
				if err := out.DownloadF32(y); err != nil {
					t.Fatal(err)
				}
				for _, v := range y[m*g.n:] {
					if v != guard {
						t.Fatalf("rows %d wrote past the last token", m)
					}
				}
				return y[:m*g.n]
			}
			// These batches read the raw weights even before the combined expansion is filled.
			coldShort := make(map[int][]float32)
			for _, m := range []int{2, 7, 8, 9, 15, 16, 17, 23} {
				coldShort[m] = project(m, true)
			}
			if g.ready.Load() != 0 {
				t.Fatal("short projections published expansion readiness")
			}
			abandoned, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			discarded, err := NewDeviceBufferF32(make([]float32, 25*g.n))
			if err != nil {
				t.Fatal(err)
			}
			defer discarded.Release()
			if err := abandoned.QMatMulResidentGroup(x, g, discarded, 25); err != nil {
				t.Fatal(err)
			}
			abandoned.Free()
			if g.ready.Load() != 0 {
				t.Fatal("discarded command buffer published group readiness")
			}
			var want []float32
			if types[0] == qtQ6_K {
				// A long first prompt populates the expansion. The first short prompt
				// must still use MPS before later short prompts can switch to raw weights.
				want = project(long, false)
				if g.ready.Load() != qGroupExpanded {
					t.Fatal("long projection initialized the short route")
				}
			}
			cold := project(25, false)
			if g.ready.Load() != qGroupExpanded|qGroupShortPrefill {
				t.Fatal("first short projection did not initialize the group")
			}
			if want == nil {
				want = project(long, false)
			}
			if !slices.Equal(cold, want[:len(cold)]) {
				t.Fatal("first short prompt differs from the longer MPS reference")
			}
			for m, got := range coldShort {
				if !slices.Equal(got, want[:len(got)]) {
					t.Fatalf("rows %d differ from the expanded reference", m)
				}
			}
			for _, m := range []int{24, 31, 32} {
				got := project(m, true)
				if !slices.Equal(got, want[:len(got)]) {
					t.Fatalf("rows %d differ after the expansion has been filled", m)
				}
			}
		})
	}
}
