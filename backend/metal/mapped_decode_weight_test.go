//go:build darwin && cgo

package metal

import (
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedDecodeOutputProjection(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const k, n, maxRows = 768, 521, 40
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
			for i := range matrix.Storage().F32() {
				matrix.Storage().F32()[i] = float32(math.Sin(float64(i)*0.041)) * 0.125
			}
			file, err := os.CreateTemp(t.TempDir(), "*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Tensors: map[string]*tensor.Tensor{"output.weight": matrix}}, map[string]gguf.QuantType{"output.weight": qt}); err != nil {
				t.Fatal(err)
			}
			pos, err := file.Seek(0, io.SeekCurrent)
			if err != nil {
				t.Fatal(err)
			}
			page := int64(os.Getpagesize())
			if err := file.Truncate((pos + page - 1) / page * page); err != nil {
				t.Fatal(err)
			}
			raw, err := gguf.OpenRaw(file.Name())
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			device := Backend{}
			mapped, err := device.MapDecodeOutputWeight(raw, "output.weight")
			if err != nil {
				t.Fatal(err)
			}
			defer mapped.Close()
			if mapped.(*mappedDecodeWeight).offset == 0 {
				t.Fatal("fixture did not exercise a nonzero file offset")
			}
			copied, err := device.UploadDecodeWeight(raw.Tensors["output.weight"].Data, uint32(qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer copied.Close()
			inputs := make([]float32, maxRows*k)
			for i := range inputs {
				inputs[i] = float32(math.Cos(float64(i)*0.037)) * 0.125
			}
			x, err := NewDeviceBufferF32(inputs)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			for _, rows := range []int{1, 3, 33, maxRows} {
				t.Run(fmt.Sprint(rows), func(t *testing.T) {
					const guard = -12345
					residual := float32(0.25)
					project := func(weight gpudecode.Weight, accumulate bool) []float32 {
						t.Helper()
						values := make([]float32, rows*n+1)
						if accumulate {
							for i := range values[:rows*n] {
								values[i] = residual
							}
						}
						values[rows*n] = guard
						out, err := NewDeviceBufferF32(values)
						if err != nil {
							t.Fatal(err)
						}
						defer out.Release()
						r, err := NewRecorder()
						if err != nil {
							t.Fatal(err)
						}
						defer r.Free()
						recorder := decodeRecorder{r}
						if accumulate {
							err = recorder.QMatMulResidentAcc(x, weight, out, rows)
						} else {
							err = recorder.QMatMulResident(x, weight, out, rows)
						}
						if err != nil {
							t.Fatal(err)
						}
						if err := r.Finish(); err != nil {
							t.Fatal(err)
						}
						if err := out.DownloadF32(values); err != nil {
							t.Fatal(err)
						}
						if values[rows*n] != guard {
							t.Fatal("projection wrote past the output rows")
						}
						return values[:rows*n]
					}
					want := project(copied, false)
					if !slices.Equal(project(mapped, false), want) {
						t.Fatal("mapped projection differs from uploaded weights")
					}
					if rows == 1 && strings.HasPrefix(DeviceName(), "Apple ") {
						for i := range want {
							want[i] += residual
						}
						if !slices.Equal(project(mapped, true), want) || !slices.Equal(project(copied, true), want) {
							t.Fatal("fused accumulation differs from the split residual add")
						}
					}
				})
			}
		})
	}
}
