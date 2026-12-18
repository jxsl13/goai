//go:build darwin && cgo

package metal_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Expert i writes the same positive activation to channel i only. This
// makes the selected IDs and their relative weights observable together.
func TestMetalRoute64Experts(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const dim, hidden, count = 256, 32, 64
	quantize := func(rows, cols int, qt gguf.QuantType) []byte {
		t.Helper()
		values := make([]float32, rows*cols)
		for i := range rows {
			values[i*cols] = 1
		}
		data, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{rows, cols}, values), qt)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	gate := quantize(hidden, dim, gguf.Q4_K)
	row := quantize(1, hidden, gguf.Q8_0)
	experts := make([]gpudecode.MoEExpert, count)
	for i := range experts {
		down := make([]byte, dim*len(row))
		copy(down[i*len(row):], row)
		experts[i] = gpudecode.MoEExpert{Gate: gate, Up: gate, Down: down}
	}
	dev := metal.Backend{}
	bank, err := dev.UploadDecodeMoEExperts(experts, dim, hidden, uint32(gguf.Q4_K), uint32(gguf.Q8_0))
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	x := make([]float32, dim)
	x[0] = 1
	scores := make([]float32, count)
	// Both candidates in lanes 0 and 31 win before the tie at zero.
	scores[63], scores[31], scores[0], scores[32] = 4, 3, 2, 2
	scores[1] = float32(math.NaN())
	ranked := []int{63, 31, 0, 32, 2, 3, 4, 5, 6}
	input, logits := profileBuffer(t, x), profileBuffer(t, scores)
	for _, k := range []int{1, 2, 3, 6, 8, 9} {
		result := make([]float32, dim)
		out := profileBuffer(t, result)
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		err = rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, 1, k, false, false, 1)
		if err == nil {
			err = rec.Finish()
		}
		rec.Free()
		if err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(result); err != nil {
			t.Fatal(err)
		}
		if !(result[63] > 0) {
			t.Fatalf("top %d: missing best expert", k)
		}
		want := make([]float64, dim)
		for _, id := range ranked[:k] {
			want[id] = math.Exp(float64(scores[id] - scores[63]))
		}
		for i, v := range result {
			if got := float64(v / result[63]); !(math.Abs(got-want[i]) <= 1e-6) {
				t.Fatalf("top %d expert %d: relative weight %g, want %g", k, i, got, want[i])
			}
		}
	}
}
