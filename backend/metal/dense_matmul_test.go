//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestDenseMatMulM2(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	for _, shape := range [][4]int{
		{1, 1024, 8, 0}, {1, 515, 4, 3}, {3, 1024, 8, 0}, {8, 515, 4, 3},
		{1, 513, 131, 0}, {1, 2048, 64, 0}, {1, 2048, 128, 0}, {1, 515, 132, 3}, {1, 2048, 256, 0},
		{8, 2048, 256, 0}, {32, 769, 517, 3}, {129, 256, 31, 5},
		{64, 64, 64, 0}, {129, 511, 133, 7}, {133, 255, 257, 0},
	} {
		m, k, n, offset := shape[0], shape[1], shape[2], shape[3]
		t.Run(fmt.Sprintf("%dx%dx%d_offset%d", m, k, n, offset), func(t *testing.T) {
			stride := n
			if offset != 0 {
				stride = n + offset + 2
			}
			input := func(count int, phase float64) []float32 {
				v := make([]float32, count)
				for i := range v {
					v[i] = float32(math.Sin(float64(i)*.143+phase) * math.Cos(float64(i/11)*.047))
				}
				return v
			}
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			x, w := input(m*k, 1.3), input(k*stride, 2.1)
			a, b := profileBuffer(t, x), profileBuffer(t, w)
			const guard = -1234567
			initial := make([]float32, m*n+7)
			for i := range initial {
				initial[i] = guard
			}
			c := profileBuffer(t, initial)
			normal, err := metal.NewRecorder()
			check(err)
			defer normal.Free()
			concurrent, err := metal.NewConcurrentRecorder()
			check(err)
			defer concurrent.Free()
			// Discard the first recording and reuse the same buffers in a
			// different recorder. Both the K reduction and row tails are local.
			check(normal.MatMulStridedB(a, b, c, m, k, n, stride, offset))
			normal.Free()
			check(concurrent.MatMulStridedB(a, b, c, m, k, n, stride, offset))
			if offset == 0 {
				check(concurrent.MatMulAcc(a, b, c, m, k, n))
			}
			check(concurrent.Finish())
			got := make([]float32, len(initial))
			check(c.DownloadF32(got))
			for row := range m {
				for col := range n {
					var want float64
					for j := range k {
						want += float64(x[row*k+j]) * float64(w[j*stride+offset+col])
					}
					if offset == 0 {
						want *= 2
					}
					v := float64(got[row*n+col])
					if !(math.Abs(v-want) <= 8e-5*(1+math.Abs(want))) {
						t.Fatalf("[%d,%d] = %g, want %g", row, col, v, want)
					}
				}
			}
			for _, v := range got[m*n:] {
				if v != guard {
					t.Fatal("wrote past the matrix")
				}
			}
		})
	}
}

func TestMatMulRejectsInvalidViews(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	a, b, c := profileBuffer(t, make([]float32, 16)), profileBuffer(t, make([]float32, 16)), profileBuffer(t, make([]float32, 16))
	half, err := metal.NewDeviceBufferF16Zeros(16)
	if err != nil {
		t.Fatal(err)
	}
	defer half.Release()
	r, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	for name, err := range map[string]error{
		"alias":  r.MatMul(a, b, a, 4, 4, 4),
		"half":   r.MatMul(a, half, c, 4, 4, 4),
		"large":  r.MatMul(a, b, c, math.MaxInt, 4, 4),
		"stride": r.MatMulStridedB(a, b, c, 4, 4, 4, 5, 2),
		"offset": r.MatMulStridedB(a, b, c, 4, 4, 4, math.MaxInt, math.MaxInt),
	} {
		if err == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestDenseMatMulRepackAfterWrite(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	const m, k, n = 129, 255, 257
	fill := func(count int, value float32) *metal.DeviceBuffer {
		data := make([]float32, count)
		for i := range data {
			data[i] = value
		}
		return profileBuffer(t, data)
	}
	a, b, next := fill(m*k, 1), fill(k*n, 2), fill(k*n, 3)
	first, second := fill(m*n, 0), fill(m*n, 0)
	rec, err := metal.NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.MatMul(a, b, first, m, k, n); err != nil {
		t.Fatal(err)
	}
	if err := rec.Blit(next, 0, b, 0, k*n); err != nil {
		t.Fatal(err)
	}
	if err := rec.MatMul(a, b, second, m, k, n); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	for i, buf := range []*metal.DeviceBuffer{first, second} {
		data := make([]float32, m*n)
		if err := buf.DownloadF32(data); err != nil {
			t.Fatal(err)
		}
		for j, value := range data {
			if value != float32((i+2)*k) {
				t.Fatalf("product %d element %d = %g", i, j, value)
			}
		}
	}
}

func TestDenseMatMulEncoder(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	requireMetalProfile(t)
	a, b, c := profileBuffer(t, make([]float32, 8*256)), profileBuffer(t, make([]float32, 256*256)), profileBuffer(t, make([]float32, 8*256))
	rec, err := metal.NewProfilingRecorder(1)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.MatMul(a, b, c, 8, 256, 256); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	profile, err := rec.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if len(profile.Events) != 1 || profile.Events[0].Label != "matmul.f32" || profile.OmittedMPS != 0 {
		t.Fatalf("unexpected matrix profile: %+v", profile)
	}
}
