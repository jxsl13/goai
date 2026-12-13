package gpu

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestNVFP4GPUProjections(t *testing.T) {
	for _, name := range []backend.Name{backend.Metal, backend.Vulkan} {
		t.Run(string(name), func(t *testing.T) {
			be, ok := backend.Get(name)
			if !ok {
				t.Skip("backend unavailable")
			}
			direct := be.(backend.QuantMatMuler)
			resident := be.(backend.ResidentQuantMatMuler)
			factory := be.(gpudecode.RecorderFactory)
			for _, shape := range [][2]int{{1, 1152}, {3, 2304}} {
				m, k := shape[0], shape[1]
				const n = 33
				weight := make([]byte, n*(k/64)*36)
				scales := []byte{0x00, 0x04, 0x13, 0x27, 0x35, 0x44, 0x50, 0x7f}
				for i := range weight {
					if i%36 < 4 {
						weight[i] = scales[(i/36+i%36)%len(scales)]
					} else {
						weight[i] = byte((i*151 + i/36*7) % 256)
					}
				}
				x := tensor.New(tensor.F32, tensor.Shape{m, k})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32((i*173)%227-113) / 256
				}
				want, err := gguf.QMatMul(x, weight, gguf.NVFP4, n, k)
				if err != nil {
					t.Fatal(err)
				}
				compare := func(path string, got []float32) {
					t.Helper()
					for i, v := range want.Storage().F32() {
						if !(math.Abs(float64(got[i]-v)) <= 1e-4*max(1, math.Abs(float64(v)))) {
							t.Fatalf("%s M=%d K=%d output %d = %g, CPU = %g", path, m, k, i, got[i], v)
						}
					}
				}
				const qt = uint32(gguf.NVFP4)
				if _, err := direct.QMatMul(x, weight[:len(weight)-1], qt, n, k); err == nil {
					t.Fatal("direct projection accepted a truncated NVFP4 block")
				}
				if _, err := resident.UploadQuant(weight, qt, n, k-1); err == nil {
					t.Fatal("resident upload accepted an unaligned NVFP4 row")
				}
				output, err := direct.QMatMul(x, weight, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				compare("direct", output.Storage().F32())
				w, err := resident.UploadQuant(weight, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				defer w.Close()
				output, err = w.QMatMul(x)
				if err != nil {
					t.Fatal(err)
				}
				compare("resident", output.Storage().F32())
				xd, err := factory.NewDecodeBuffer(x.Storage().F32())
				if err != nil {
					t.Fatal(err)
				}
				defer xd.Release()
				yd, err := factory.NewDecodeBuffer(make([]float32, m*n))
				if err != nil {
					t.Fatal(err)
				}
				defer yd.Release()
				checkRecorder := func(path string, w gpudecode.Weight) {
					t.Helper()
					r, err := factory.NewDecodeRecorder()
					if err != nil {
						t.Fatal(err)
					}
					defer r.Free()
					if err := r.QMatMulResident(xd, w, yd, m); err != nil {
						t.Fatal(err)
					}
					if err := r.Finish(); err != nil {
						t.Fatal(err)
					}
					got := make([]float32, m*n)
					if err := yd.DownloadF32(got); err != nil {
						t.Fatal(err)
					}
					compare(path, got)
				}
				checkRecorder("recorder", w)
				if mapper, ok := be.(interface {
					MapDecodeWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
				}); ok {
					raw := openNVFP4MappedFixture(t, weight, n, k)
					mapped, err := mapper.MapDecodeWeight(raw, "weights")
					if err != nil {
						t.Fatal(err)
					}
					defer mapped.Close()
					checkRecorder("mapped recorder", mapped)
				}
			}
		})
	}
}

func openNVFP4MappedFixture(t *testing.T, weight []byte, n, k int) *gguf.RawFileHandle {
	t.Helper()
	// GGUF stores inner dimensions first. One padding page keeps the mapping
	// available to Metal even if the tensor ends partway through a page.
	data := []byte("GGUF")
	data = binary.LittleEndian.AppendUint32(data, 3)
	data = binary.LittleEndian.AppendUint64(data, 1)
	data = binary.LittleEndian.AppendUint64(data, 0)
	data = binary.LittleEndian.AppendUint64(data, 7)
	data = append(data, []byte("weights")...)
	data = binary.LittleEndian.AppendUint32(data, 2)
	data = binary.LittleEndian.AppendUint64(data, uint64(k))
	data = binary.LittleEndian.AppendUint64(data, uint64(n))
	data = binary.LittleEndian.AppendUint32(data, uint32(gguf.NVFP4))
	data = binary.LittleEndian.AppendUint64(data, 0)
	data = append(data, make([]byte, (-len(data))&31)...)
	data = append(data, weight...)
	data = append(data, make([]byte, os.Getpagesize())...)
	path := filepath.Join(t.TempDir(), "weights.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw
}
