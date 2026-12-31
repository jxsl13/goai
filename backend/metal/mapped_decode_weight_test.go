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

func TestMappedDecodeProjection(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const maxRows = 300
	for _, shape := range []struct {
		qt         gguf.QuantType
		k, n       int
		decodeOnly bool
	}{{gguf.Q4_K, 768, 521, false}, {gguf.Q5_K, 768, 521, false}, {gguf.Q6_K, 768, 521, false}, {gguf.Q8_0, 768, 521, false},
		{gguf.Q2_K, 768, 521, true}, {gguf.Q2_K, 768, 512, true}, {gguf.Q3_K, 768, 521, true},
		{gguf.Q5_K, 2048, 3072, true}, // wide Q5_K decode
		{gguf.Q5_K, 4096, 4096, true}, // Qwen state projection
		{gguf.Q5_K, 4096, 8192, true}, // Qwen QKV projection
		{gguf.Q5_0, 768, 521, false}, {gguf.Q5_1, 768, 521, false},
		{gguf.BF16, 515, 521, false}, {gguf.BF16, 2048, 65, false}} {
		qt, k, n := shape.qt, shape.k, shape.n
		narrowQ5 := qt == gguf.Q5_K && k == 4096 && (n == 4096 || n == 8192)
		packedLabel := ""
		switch qt {
		case gguf.Q2_K:
			packedLabel = "qmatmul.q2_k.packed"
			if n%32 == 0 {
				packedLabel += ".aligned"
			}
		case gguf.Q3_K:
			packedLabel = "qmatmul.q3_k.packed"
		case gguf.Q5_K:
			if narrowQ5 {
				packedLabel = "qmatmul.q5_k.narrow"
			}
		}
		deviceName := DeviceName()
		packedDevice := strings.HasPrefix(deviceName, "Apple M2") && (!narrowQ5 || deviceName == "Apple M2 Pro")
		t.Run(fmt.Sprintf("%v/%dx%d", qt, k, n), func(t *testing.T) {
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
			mapped, err := device.MapDecodeWeight(raw, "output.weight")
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
			rowCounts := []int{1, 3, 33, 40, maxRows}
			if packedLabel != "" && !narrowQ5 {
				rowCounts = rowCounts[:2]
			} else if shape.decodeOnly {
				rowCounts = rowCounts[:1]
			}
			inputs := make([]float32, rowCounts[len(rowCounts)-1]*k)
			for i := range inputs {
				inputs[i] = float32(math.Cos(float64(i)*0.037)) * 0.125
			}
			x, err := NewDeviceBufferF32(inputs)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			for _, rows := range rowCounts {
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
						packed := rows == 1 && packedLabel != "" && packedDevice
						var r *Recorder
						if packed {
							r, err = NewProfilingRecorder(8)
						} else {
							r, err = NewRecorder()
						}
						if err != nil {
							t.Fatal(err)
						}
						defer r.Free()
						recorder := decodeRecorder{r}
						if accumulate {
							err = recorder.QMatMulResidentAcc(x, weight, out, rows)
						} else {
							err = r.QMatMulResident(x, weight, out, rows)
						}
						if err != nil {
							t.Fatal(err)
						}
						if err := r.Finish(); err != nil {
							t.Fatal(err)
						}
						if packed {
							profile, err := r.Profile()
							if err != nil {
								t.Fatal(err)
							}
							wantLabel := packedLabel
							if accumulate {
								wantLabel = "qmatmul.q5_k.acc"
							}
							if len(profile.Events) != 1 || profile.Events[0].Label != wantLabel {
								t.Fatalf("expected %s, got %+v", wantLabel, profile.Events)
							}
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
					if packedLabel != "" || (qt == gguf.BF16 || qt == gguf.Q5_0 || qt == gguf.Q5_1) && rows == 3 {
						input := tensor.WrapFloat32(tensor.Shape{rows, k}, inputs[:rows*k])
						host, err := gguf.QMatMul(input, raw.Tensors["output.weight"].Data, qt, n, k)
						if err != nil {
							t.Fatal(err)
						}
						for i, value := range host.Storage().F32() {
							if delta := math.Abs(float64(want[i] - value)); !(delta < 2e-5*(1+math.Abs(float64(value)))) {
								t.Fatalf("result[%d] = %g, CPU = %g", i, want[i], value)
							}
						}
					}
					canAccumulate := (qt == gguf.Q4_K || qt == gguf.Q6_K) && strings.HasPrefix(deviceName, "Apple ") ||
						narrowQ5 && n == 4096 && packedDevice
					if rows == 1 && canAccumulate {
						for i := range want {
							want[i] += residual
						}
						for _, weight := range []gpudecode.Weight{mapped, copied} {
							got := project(weight, true)
							if !narrowQ5 && !slices.Equal(got, want) {
								t.Fatal("fused accumulation differs from the split residual add")
							}
							if narrowQ5 {
								for i, value := range want {
									if delta := math.Abs(float64(got[i] - value)); !(delta < 2e-5*(1+math.Abs(float64(value)))) {
										t.Fatalf("fused result[%d] = %g, split = %g", i, got[i], value)
									}
								}
							}
						}
					}
				})
			}
		})
	}
}

func TestMappedQuantExpertProjection(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const width, outputs = 256, 512
	for _, qt := range []gguf.QuantType{gguf.Q8_0, gguf.Q4_K, gguf.Q6_K, gguf.Q5_1} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			matrix := tensor.New(tensor.F32, tensor.Shape{2, outputs, width})
			for i := range matrix.Numel() {
				matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .029))
			}
			file, err := os.CreateTemp(t.TempDir(), "*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			const name = "expert.weight"
			if err := gguf.WriteQuantized(file, &gguf.File{Tensors: map[string]*tensor.Tensor{name: matrix}}, map[string]gguf.QuantType{name: qt}); err != nil {
				t.Fatal(err)
			}
			size, err := file.Seek(0, io.SeekCurrent)
			if err != nil {
				t.Fatal(err)
			}
			page := int64(os.Getpagesize())
			if err := file.Truncate((size + page - 1) / page * page); err != nil {
				t.Fatal(err)
			}
			raw, err := gguf.OpenRaw(file.Name())
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			pages, offset, ok := raw.MappedTensorPages(name)
			if !ok {
				t.Fatal("expected mapped file pages")
			}
			bank := raw.Tensors[name].Data
			start := len(bank) / 2
			mapped, err := (Backend{}).MapQuant(pages, offset+start, uint32(qt), outputs, width)
			if err != nil {
				t.Fatal(err)
			}
			defer mapped.Close()
			copied, err := (Backend{}).UploadQuant(bank[start:], uint32(qt), outputs, width)
			if err != nil {
				t.Fatal(err)
			}
			defer copied.Close()
			for _, rows := range []int{1, 24} {
				x := tensor.New(tensor.F32, tensor.Shape{rows, width})
				for i := range x.Numel() {
					x.Storage().F32()[i] = 0.125 * float32(math.Cos(float64(i)*.037))
				}
				got, err := mapped.QMatMul(x)
				if err != nil {
					t.Fatal(err)
				}
				want, err := copied.QMatMul(x)
				if err != nil {
					t.Fatal(err)
				}
				g, w := got.Storage().F32(), want.Storage().F32()
				if rows > 1 && (qt == gguf.Q4_K || qt == gguf.Q6_K) {
					// The tiled path rounds the operands and result through half precision.
					for i, v := range w {
						delta := math.Abs(float64(v - g[i]))
						if math.IsNaN(delta) || delta > 0.015 {
							t.Fatalf("%d rows: logit %d differs by %g", rows, i, delta)
						}
					}
				} else if !slices.Equal(g, w) {
					t.Fatalf("%d rows: mapped and copied projections differ", rows)
				}
			}
		})
	}
}

func TestMappedQKVGroupOffsets(t *testing.T) {
	if !Available() || !strings.HasPrefix(DeviceName(), "Apple M2") {
		t.Skip("requires the Metal short-prefill kernel")
	}
	const k = 256
	widths := [...]int{512, 64, 64}
	types := [...]gguf.QuantType{gguf.Q4_K, gguf.Q4_K, gguf.Q6_K}
	names := [...]string{"q.weight", "k.weight", "v.weight"}
	matrices := make(map[string]*tensor.Tensor)
	format := make(map[string]gguf.QuantType)
	for i, name := range names {
		matrix := tensor.New(tensor.F32, tensor.Shape{widths[i], k})
		for j := range matrix.Storage().F32() {
			matrix.Storage().F32()[j] = float32(math.Sin(float64(j)*0.037+float64(i))) * 0.125
		}
		matrices[name], format[name] = matrix, types[i]
	}
	file, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Tensors: matrices}, format); err != nil {
		t.Fatal(err)
	}
	size, err := file.Seek(0, io.SeekCurrent)
	if err != nil {
		t.Fatal(err)
	}
	page := int64(os.Getpagesize())
	if err := file.Truncate((size + page - 1) / page * page); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dev := Backend{}
	var mapped, copied [3]gpudecode.Weight
	for i, name := range names {
		mapped[i], err = dev.MapDecodeWeight(raw, name)
		if err != nil {
			t.Fatal(err)
		}
		defer mapped[i].Close()
		if mapped[i].(*mappedDecodeWeight).offset == 0 {
			t.Fatalf("%s fixture did not exercise a mapped offset", name)
		}
		copied[i], err = dev.UploadDecodeWeight(raw.Tensors[name].Data, uint32(types[i]), widths[i], k)
		if err != nil {
			t.Fatal(err)
		}
		defer copied[i].Close()
	}
	direct, err := NewResidentQGroup(mapped[:]...)
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	if direct.handle != nil || direct.MaxPrefillRows() != 32 || !direct.SupportsShortPrefill() || direct.SupportsSingleToken() {
		t.Fatal("mapped QKV group must use direct small-batch tiles without expanding its weights")
	}
	reference, err := NewResidentQGroup(copied[:]...)
	if err != nil {
		t.Fatal(err)
	}
	defer reference.Close()
	for _, rows := range []int{2, 4, 17} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			values := make([]float32, rows*k)
			for i := range values {
				values[i] = float32(math.Cos(float64(i)*0.057)) * 0.25
			}
			input, err := NewDeviceBufferF32(values)
			if err != nil {
				t.Fatal(err)
			}
			defer input.Release()
			project := func(group *ResidentQGroup) []float32 {
				t.Helper()
				out, err := NewDeviceBufferF32(make([]float32, rows*group.n))
				if err != nil {
					t.Fatal(err)
				}
				defer out.Release()
				rec, err := NewRecorder()
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResidentGroup(input, group, out, rows); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				host := make([]float32, rows*group.n)
				if err := out.DownloadF32(host); err != nil {
					t.Fatal(err)
				}
				return host
			}
			if !slices.Equal(project(direct), project(reference)) {
				t.Fatal("mapped offsets changed grouped QKV results")
			}
		})
	}
}

func TestQuantResidualFallbackPreservesBarrier(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const rows, k, n = 2, 256, 8
	device := Backend{}
	weight, err := device.UploadDecodeWeight(make([]byte, n*144), uint32(gguf.Q4_K), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	x, err := device.NewDecodeBuffer(make([]float32, rows*k))
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	out, err := device.NewDecodeBuffer(make([]float32, rows*n))
	if err != nil {
		t.Fatal(err)
	}
	defer out.Release()
	rec, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.Barrier(); err != nil {
		t.Fatal(err)
	}
	if err := (decodeRecorder{rec}).QMatMulResidentAcc(x, weight, out, rows); err != gpudecode.ErrQuantAccUnsupported {
		t.Fatalf("accumulate outside the paired shape returned %v", err)
	}
	if !rec.pendingBarrier {
		t.Fatal("declining a fused residual consumed the pending barrier")
	}
}

func TestMappedLlamaPromptMinRows(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	for _, tc := range []struct {
		qt   uint32
		want int
	}{
		{qtQ2_K, 3}, {qtQ3_K, 3}, {qtIQ2_XS, 3}, {qtIQ3_S, 3},
		{qtIQ1_M, 8}, {qtIQ4_NL, 5}, {qtIQ4_XS, 5}, {qtQ4_1, 6},
		{qtQ4_K, 0}, {qtQ8_0, 0}, {qtIQ1_S, 0},
	} {
		w := mappedDecodeWeight{k: 2048, n: 5632, qt: tc.qt}
		if got := w.LlamaPromptMinRows(); got != tc.want {
			t.Errorf("type %d: got %d, want %d", tc.qt, got, tc.want)
		}
		w.n = 4096
		if w.LlamaPromptMinRows() != 0 {
			t.Errorf("type %d: accepted unmeasured width", tc.qt)
		}
	}
}

func TestMappedShortPromptSampleRows(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	for _, tc := range []struct {
		qt         uint32
		k, n, want int
	}{
		{qtIQ4_XS, 4096, 12288, 64},
		{qtIQ4_XS, 2048, 12288, 0},
		{qtIQ4_XS, 4096, 4096, 0},
		{qtIQ4_NL, 4096, 12288, 0},
		{qtQ4_K, 4096, 12288, 64},
		{qtQ4_K, 2560, 9216, 64},
		{qtQ4_K, 1024, 3584, 64},
		{qtQ4_K, 2048, 6144, 64},
		{qtQ4_K, 2048, 9216, 0},
		{qtQ4_K, 4096, 9216, 0},
		{qtQ4_K, 2560, 3584, 0},
	} {
		w := mappedDecodeWeight{qt: tc.qt, k: tc.k, n: tc.n}
		if got := w.ShortPromptSampleRows(); got != tc.want {
			t.Errorf("type %d, %dx%d: got %d, want %d", tc.qt, tc.k, tc.n, got, tc.want)
		}
	}
}

func TestMappedDensePromptSampleRows(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	for _, tc := range []struct {
		arch       string
		k, n, want int
	}{
		{"phi3", 8192, 3072, 64},
		{"granite", 8192, 2560, 64},
		{"qwen2", 18944, 3584, 64},
		{"qwen3", 9728, 2560, 0},
		{"llama", 8192, 3072, 0},
		{"phi3", 8192, 2560, 0},
		{"granite", 9728, 2560, 0},
	} {
		w := mappedDecodeWeight{k: tc.k, n: tc.n, qt: qtQ6_K, model: &gguf.RawFileHandle{
			RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": tc.arch}},
		}}
		if got := w.DensePromptSampleRows(); got != tc.want {
			t.Errorf("%+v: got %d rows", tc, got)
		}
		w.qt = qtQ4_K
		if w.DensePromptSampleRows() != 0 {
			t.Errorf("%+v: accepted unmeasured down projection", tc)
		}
	}
}
