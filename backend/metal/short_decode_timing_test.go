//go:build darwin && cgo

package metal_test

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
)

// TestShortDecodeKernelTimings records GPU time for 32 serial dispatches,
// keeping inputs, outputs and all command construction outside that interval.
func TestShortDecodeKernelTimings(t *testing.T) {
	path := os.Getenv("GOAI_SHORT_DECODE_KERNEL_CSV")
	if testing.Short() || path == "" || !metal.Available() {
		t.Skip("set GOAI_SHORT_DECODE_KERNEL_CSV on a Metal device")
	}
	rows := [][]string{{"heads", "kv_heads", "f16_kv", "keys", "sample", "gpu_ns_per_dispatch"}}
	for _, layout := range [][2]int{{1, 1}, {4, 1}, {8, 8}, {16, 1}, {32, 4}, {32, 32}} {
		for _, half := range []bool{false, true} {
			t.Run(fmt.Sprintf("%d_%d/%t", layout[0], layout[1], half), func(t *testing.T) {
				makeBuffer := func(n int, offset float64, half bool) *metal.DeviceBuffer {
					t.Helper()
					data := make([]float32, n)
					for i := range data {
						data[i] = float32(math.Sin(float64(i)*.07 + offset))
					}
					b := profileBuffer(t, data)
					if !half {
						return b
					}
					h, err := metal.NewDeviceBufferF16Zeros(n)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(h.Release)
					rec, err := metal.NewRecorder()
					if err != nil {
						t.Fatal(err)
					}
					defer rec.Free()
					if err := rec.CopyF32ToF16(b, 0, h, 0, n); err != nil {
						t.Fatal(err)
					}
					if err := rec.Finish(); err != nil {
						t.Fatal(err)
					}
					return h
				}
				heads, kvHeads := layout[0], layout[1]
				dim := heads * 64
				q, out := makeBuffer(dim, 0, false), makeBuffer(dim, 0, false)
				k, v := makeBuffer(127*kvHeads*64, 2, half), makeBuffer(127*kvHeads*64, 3, half)
				for _, keys := range []int{1, 8, 32, 63, 96, 127} {
					run := func() float64 {
						t.Helper()
						rec, err := metal.NewRecorder()
						if err != nil {
							t.Fatal(err)
						}
						defer rec.Free()
						project := rec.MHA
						if half {
							project = rec.MHAF16KV
						}
						const batch = 32
						for range batch {
							if err := project(q, k, v, out, 1, keys, dim, heads, kvHeads, 64, 1, 0, .125); err != nil {
								t.Fatal(err)
							}
						}
						if err := rec.Finish(); err != nil {
							t.Fatal(err)
						}
						return metal.LastGPUSeconds() * 1e9 / batch
					}
					deadline := time.Now().Add(25 * time.Millisecond)
					for time.Now().Before(deadline) {
						run()
					}
					for sample := 1; sample <= 9; sample++ {
						rows = append(rows, []string{strconv.Itoa(heads), strconv.Itoa(kvHeads), strconv.FormatBool(half), strconv.Itoa(keys), strconv.Itoa(sample), strconv.FormatFloat(run(), 'f', 3, 64)})
					}
				}
			})
		}
	}
	if t.Failed() {
		return
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := csv.NewWriter(f).WriteAll(rows)
	closeErr := f.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
}
