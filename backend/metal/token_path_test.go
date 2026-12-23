//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// The recorder picks a token and decodes its embedding in one submission.
// Both must agree with the host path to the bit.
func TestTokenPathMatchesHost(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const rows, width = 300, 2560
	for _, qt := range []gguf.QuantType{gguf.Q8_0, gguf.Q4_K, gguf.Q6_K} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			matrix := tensor.New(tensor.F32, tensor.Shape{rows, width})
			for i := range matrix.Storage().F32() {
				matrix.Storage().F32()[i] = float32(math.Sin(float64(i)*0.041)+0.3*math.Cos(float64(i)*1.7)) * 0.125
			}
			const name = "token_embd.weight"
			raw := mappedTokenTable(t, name, matrix, qt)
			mapped, err := (Backend{}).MapDecodeWeight(raw, name)
			if err != nil {
				t.Fatal(err)
			}
			defer mapped.Close()
			copied, err := (Backend{}).UploadDecodeWeight(raw.Tensors[name].Data, uint32(qt), rows, width)
			if err != nil {
				t.Fatal(err)
			}
			defer copied.Close()
			if r := (decodeRecorder{}); !r.CanGatherToken(mapped, width) || !r.CanGatherToken(copied, width) || r.CanGatherToken(mapped, width/2) {
				t.Fatal("wrong support for the table width")
			}
			for i, token := range []int{0, 1, 137, rows - 1} {
				table, scale := mapped, float32(1)
				if i%2 == 1 {
					table, scale = copied, 1.5
				}
				logits := make([]float32, rows)
				logits[token] = 2
				got, picked := runTokenPath(t, logits, rows, func(r decodeRecorder, tokens, out *DeviceBuffer) error {
					return r.GatherToken(table, tokens, 1, out, scale)
				}, width)
				want := make([]float32, width)
				if err := raw.Tensors[name].GatherRowsF32(want, []int{token}); err != nil {
					t.Fatal(err)
				}
				for j := range want {
					want[j] *= scale
				}
				if picked != token || !slices.Equal(got, want) {
					t.Fatalf("token %d: picked %d, equal row %v", token, picked, slices.Equal(got, want))
				}
			}
		})
	}
}

func TestGreedyTokenMatchesHostScan(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, width := range []int{1, 31, 4096, 4097, 151936, 248320} {
		noise := make([]float32, width)
		for i := range noise {
			noise[i] = float32(math.Sin(float64(i) * 1.37))
		}
		for name, points := range map[string]map[int]float32{
			"noise":           {},
			"last":            {width - 1: 3},
			"tie in chunk":    {width / 3: 3, width/3 + 1: 3},
			"tie across":      {width / 5: 3, width - 1: 3},
			"infinite":        {width / 2: inf},
			"nan first":       {0: nan, width - 1: 3},
			"nan inside":      {width / 2: nan, width - 1: 3},
			"nan before peak": {max(0, width-2): nan, width - 1: 3},
		} {
			logits := slices.Clone(noise)
			for i, v := range points {
				logits[min(i, width-1)] = v
			}
			checkGreedyToken(t, fmt.Sprintf("%s of %d", name, width), logits)
		}
		for name, v := range map[string]float32{"equal": 0, "all nan": nan, "all negative infinity": -inf} {
			checkGreedyToken(t, fmt.Sprintf("%s of %d", name, width), slices.Repeat([]float32{v}, width))
		}
	}
}

func checkGreedyToken(t *testing.T, name string, logits []float32) {
	t.Helper()
	host, err := NewDeviceBufferF32(logits)
	if err != nil {
		t.Fatal(err)
	}
	defer host.Release()
	want, err := host.ArgmaxN(len(logits))
	if err != nil {
		t.Fatal(err)
	}
	if _, got := runTokenPath(t, logits, len(logits), nil, 1); got != want {
		t.Fatalf("%s: got token %d, want %d", name, got, want)
	}
}

func runTokenPath(t *testing.T, logits []float32, vocab int, gather func(decodeRecorder, *DeviceBuffer, *DeviceBuffer) error, width int) ([]float32, int) {
	t.Helper()
	buffers := make([]*DeviceBuffer, 3)
	for i, data := range [][]float32{logits, make([]float32, 2), make([]float32, width)} {
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		defer b.Release()
		buffers[i] = b
	}
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	m := decodeRecorder{r: r}
	if err := m.GreedyToken(buffers[0], buffers[1], 1, vocab); err != nil {
		t.Fatal(err)
	}
	if gather != nil {
		if err := gather(m, buffers[1], buffers[2]); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	ids, row := make([]float32, 2), make([]float32, width)
	if err := buffers[1].DownloadF32(ids); err != nil {
		t.Fatal(err)
	}
	if err := buffers[2].DownloadF32(row); err != nil {
		t.Fatal(err)
	}
	return row, int(math.Float32bits(ids[1]))
}

func mappedTokenTable(t *testing.T, name string, matrix *tensor.Tensor, qt gguf.QuantType) *gguf.RawFileHandle {
	t.Helper()
	path := filepath.Join(t.TempDir(), "table.gguf")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Tensors: map[string]*tensor.Tensor{name: matrix}}, map[string]gguf.QuantType{name: qt}); err != nil {
		t.Fatal(err)
	}
	info, err := file.Stat()
	if err != nil {
		t.Fatal(err)
	}
	page := int64(os.Getpagesize())
	if err := file.Truncate((info.Size() + page - 1) / page * page); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw
}
