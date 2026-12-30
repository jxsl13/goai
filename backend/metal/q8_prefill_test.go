//go:build darwin && cgo

package metal_test

import (
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
)

func q8PrefillBlocks(inputs, outputs int) []byte {
	data := make([]byte, outputs*(inputs/32)*34)
	for b := range len(data) / 34 {
		// 0x2e66 is exactly 0.0999755859375. Its product with a signed
		// byte generally needs more mantissa bits than a half can store.
		scale := uint16(0x2e66)
		if b%2 != 0 {
			scale |= 0x8000
		}
		binary.LittleEndian.PutUint16(data[b*34:], scale)
		for j := range 32 {
			data[b*34+2+j] = byte(b*31 + j*13)
		}
	}
	return data
}

func TestQ8PrefillF32(t *testing.T) {
	dev := metal.Backend{}
	if !metal.Available() || !dev.SupportsF32Q8Prefill() {
		t.Skip("requires the M2 Pro FP32 Q8 prefill pipeline")
	}
	const k, n = 2048, 512
	data := q8PrefillBlocks(k, n)
	weight, err := dev.UploadDecodeWeight(data, uint32(gguf.Q8_0), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	for _, rows := range []int{64, 65, 95, 96, 127, 511, 2048, 2049} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			input := make([]float32, rows*k)
			amplitudes := [...]float32{1 + 1.0/4096, 65536.25, 1.0 / (1 << 26)}
			for row := range rows {
				amplitude := float32(1)
				if rows > 64 && rows <= 2048 {
					amplitude = amplitudes[row%len(amplitudes)]
				}
				input[row*k+(row*37+31)%k] = amplitude
			}
			x := profileBuffer(t, input)
			const guard = float32(-1234567)
			got := make([]float32, (rows+1)*n)
			for i := range got {
				got[i] = guard
			}
			out := profileBuffer(t, got)
			var trace backend.RecorderProfile
			var r gpudecode.Recorder
			var err error
			profile := metal.RecorderProfilingAvailable()
			if profile {
				r, err = dev.NewDecodeProfilingRecorder(32, &trace)
			} else {
				r, err = dev.NewDecodeRecorder()
			}
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err = r.QMatMulResident(x, weight, out, rows); err != nil {
				t.Fatal(err)
			}
			if err = r.Finish(); err != nil {
				t.Fatal(err)
			}
			used := false
			for _, event := range trace.Events {
				if event.Label == "qmatmul.q8_0.prefill_f32" {
					used = true
				}
			}
			want := rows > 64 && rows <= 2048
			if profile && used != want {
				t.Fatalf("FP32 dispatch = %t, want %t", used, want)
			}
			if err = out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for _, v := range got[rows*n:] {
				if v != guard {
					t.Fatal("overwrote output guard")
				}
			}
			if !want {
				return
			}
			for row := range rows {
				channel := (row*37 + 31) % k
				for col := range n {
					b := col*(k/32) + channel/32
					scale := float32(0.0999755859375)
					if b%2 != 0 {
						scale = -scale
					}
					expected := input[row*k+channel] * (scale * float32(int8(data[b*34+2+channel%32])))
					if v := got[row*n+col]; v != expected {
						t.Fatalf("row %d col %d = %g, want %g", row, col, v, expected)
					}
				}
			}
		})
	}
}

// BenchmarkMetalQ8Prefill times a complete resident Q8_0 product, including GPU completion.
func BenchmarkMetalQ8Prefill(b *testing.B) {
	benchmarkQ8Prefill(b, 2048, 8192, []int{64, 65, 95, 127, 511, 1024})
}

func BenchmarkMetalQ8Gate27B(b *testing.B) {
	benchmarkQ8Prefill(b, 5120, 96, []int{16, 32, 64, 96, 128, 192, 256})
}

func benchmarkQ8Prefill(b *testing.B, k, n int, sizes []int) {
	dev := metal.Backend{}
	if !metal.Available() {
		b.Skip("requires Metal")
	}
	w, err := dev.UploadDecodeWeight(q8PrefillBlocks(k, n), uint32(gguf.Q8_0), n, k)
	if err != nil {
		b.Fatal(err)
	}
	defer w.Close()
	for _, rows := range sizes {
		b.Run(fmt.Sprint(rows), func(b *testing.B) {
			data := make([]float32, rows*k)
			for i := range data {
				data[i] = float32(i%223-111) / 113
			}
			x := profileBuffer(b, data)
			out := profileBuffer(b, make([]float32, rows*n))
			step := func() {
				b.Helper()
				r, err := dev.NewDecodeRecorder()
				if err != nil {
					b.Fatal(err)
				}
				defer r.Free()
				r.(interface{ SetBatchWeightCache(bool) }).SetBatchWeightCache(false)
				if err = r.QMatMulResident(x, w, out, rows); err != nil {
					b.Fatal(err)
				}
				if err = r.Finish(); err != nil {
					b.Fatal(err)
				}
			}
			step()
			for b.Loop() {
				step()
			}
		})
	}
}
