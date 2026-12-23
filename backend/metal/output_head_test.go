//go:build darwin && cgo

package metal

import (
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// A screened projection must keep the winner of a full one and give every
// remaining token the same logit to the bit.
func TestGreedyLogitsKeepTheWinner(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	for _, shape := range []struct{ vocab, width int }{{1, 256}, {1003, 256}, {4100, 768}, {2048, 1024}, {9001, 2560}} {
		t.Run(fmt.Sprintf("%dx%d", shape.vocab, shape.width), func(t *testing.T) {
			vocab, width := shape.vocab, shape.width
			rng := rand.New(rand.NewPCG(uint64(vocab), uint64(width)))
			matrix := tensor.New(tensor.F32, tensor.Shape{vocab, width})
			weights := matrix.Storage().F32()
			for i := range weights {
				// Rows of a real head differ in size.
				size := 0.01 * float32(1+i/width%3)
				weights[i] = float32(rng.NormFloat64()) * size
			}
			const name = "output.weight"
			raw := mappedTokenTable(t, name, matrix, gguf.Q6_K)
			weight, err := (Backend{}).MapDecodeWeight(raw, name)
			if err != nil {
				t.Fatal(err)
			}
			defer weight.Close()
			screen, err := (Backend{}).NewHeadScreen(weight, raw.Tensors[name].Data, vocab, width)
			if err != nil {
				t.Fatal(err)
			}
			defer screen.Close()

			// Each input favors one token. The first and last rows and the
			// padded group must be able to win. The last input favors none.
			// The offset shows errors that cancel for inputs around zero.
			targets := []int{0, vocab - 1, vocab / 2, min(vocab-1, vocab&^7), vocab / 3, -1}
			inputs := make([]float32, len(targets)*width)
			for i, target := range targets {
				x := inputs[i*width : (i+1)*width]
				for j := range x {
					x[j] = float32(rng.NormFloat64()) + 1
					if target >= 0 {
						x[j] += 60 * weights[target*width+j]
					}
				}
			}
			for rows := 1; rows <= headScreenInputs; rows++ {
				for first := 0; first+rows <= len(targets); first++ {
					x := inputs[first*width : (first+rows)*width]
					got := runGreedyLogits(t, x, screen, rows, vocab)
					for row := range rows {
						want := runFullLogits(t, x[row*width:(row+1)*width], weight, vocab)
						dropped := compareScreened(t, got[row*vocab:(row+1)*vocab], want)
						if vocab > 1000 && targets[first+row] >= 0 && dropped < vocab/2 {
							t.Fatalf("the screen dropped only %d tokens beside a clear winner", dropped)
						}
					}
				}
			}
		})
	}
}

// compareScreened returns the number of dropped tokens.
func compareScreened(t *testing.T, got, want []float32) int {
	t.Helper()
	best, winner, dropped := 0, 0, 0
	for i := range want {
		if want[i] > want[best] {
			best = i
		}
		if got[i] > got[winner] {
			winner = i
		}
		if math.IsInf(float64(got[i]), -1) {
			dropped++
		} else if got[i] != want[i] {
			t.Fatalf("token %d: logit %v, want %v", i, got[i], want[i])
		}
	}
	if winner != best || got[best] != want[best] {
		t.Fatalf("winner %d with %v, want %d with %v", winner, got[winner], best, want[best])
	}
	return dropped
}

func runFullLogits(t *testing.T, x []float32, weight tokenWeight, vocab int) []float32 {
	t.Helper()
	return runLogits(t, x, vocab, func(r decodeRecorder, in, out *DeviceBuffer) error {
		return r.QMatMulResident(in, weight, out, 1)
	})
}

func runGreedyLogits(t *testing.T, x []float32, screen io.Closer, rows, vocab int) []float32 {
	t.Helper()
	return runLogits(t, x, rows*vocab, func(r decodeRecorder, in, out *DeviceBuffer) error {
		if !r.CanScreenLogits(screen, rows) {
			return fmt.Errorf("no screen for %d rows", rows)
		}
		return r.GreedyLogits(in, screen, out, rows)
	})
}

type tokenWeight interface{ Close() error }

func runLogits(t *testing.T, x []float32, n int, record func(r decodeRecorder, in, out *DeviceBuffer) error) []float32 {
	t.Helper()
	in, err := NewDeviceBufferF32(x)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Release()
	result := make([]float32, n)
	out, err := NewDeviceBufferF32(result)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Release()
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := record(decodeRecorder{r: r}, in, out); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := out.DownloadF32(result); err != nil {
		t.Fatal(err)
	}
	return result
}

// The spread of the screened logits must match the predicted deviation, or
// the bound does not mean what it says.
func TestHeadScreenPredictsItsError(t *testing.T) {
	const blocks = 512
	rng := rand.New(rand.NewPCG(1, 2))
	matrix := tensor.New(tensor.F32, tensor.Shape{blocks, 256})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(rng.NormFloat64())
	}
	raw := mappedTokenTable(t, "w", matrix, gguf.Q6_K)
	data := raw.Tensors["w"].Data
	codes, scales, units := headPlaneBytes(blocks, 256)
	plane, s, u := make([]uint32, codes/4), make([]byte, scales), make([]byte, units)
	fillHeadPlane(plane, s, u, data)
	step, deviation := headCenters(data)
	var sum, square float64
	for b := range blocks {
		block := data[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
		if string(s[16*b:16*b+16]) != string(block[192:208]) || string(u[2*b:2*b+2]) != string(block[208:]) {
			t.Fatalf("block %d: wrong scales", b)
		}
		for i := range 256 {
			band := i % 128 / 32
			low := block[64*(i/128)+32*(band%2)+i%32] >> (band / 2 * 4) & 15
			high := block[128+32*(i/128)+i%32] >> (2 * band) & 3
			code := plane[16*b+i/16] >> (16*(i%2) + 2*(i%16/2)) & 3
			if code != uint32(high) {
				t.Fatalf("block %d weight %d: code %d, want %d", b, i, code, high)
			}
			e := float64(int(low)|int(high)<<4) - 32 - (float64(code)-1.5)*float64(step)
			sum += e
			square += e * e
		}
	}
	n := float64(256 * blocks)
	if got := math.Sqrt(square / n); math.Abs(got-deviation) > 1e-3 || math.Abs(sum/n) > 0.6 {
		t.Fatalf("error %v with mean %v, predicted %v", got, sum/n, deviation)
	}
}

func TestHeadScreenRejectsOtherWeights(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	b := Backend{}
	if n := b.HeadScreenBytes(qtQ6_K, 248320, 4096); n != 248320*1312 {
		t.Fatalf("screen of a 9B head takes %d bytes", n)
	}
	if n := b.HeadScreenBytes(qtQ6_K, 1003, 256); n != 1008*82 {
		t.Fatalf("1003 rows take %d bytes, want whole groups of eight rows", n)
	}
	for _, c := range []struct {
		format       uint32
		vocab, width int
	}{{qtQ4_K, 1024, 512}, {qtQ8_0, 1024, 512}, {qtQ6_K, 0, 512}, {qtQ6_K, 1024, 300}, {qtQ6_K, 1 << 28, 4096}} {
		if n := b.HeadScreenBytes(c.format, c.vocab, c.width); n != 0 {
			t.Errorf("%v: %d bytes for an unsupported projection", c, n)
		}
	}
	raw := mappedTokenTable(t, "w", tensor.New(tensor.F32, tensor.Shape{16, 256}), gguf.Q6_K)
	weight, err := b.MapDecodeWeight(raw, "w")
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	data := raw.Tensors["w"].Data
	if _, err := b.NewHeadScreen(weight, data[1:], 16, 256); err == nil {
		t.Error("accepted truncated weights")
	}
	screen, err := b.NewHeadScreen(weight, data, 16, 256)
	if err != nil {
		t.Fatal(err)
	}
	var r decodeRecorder
	if r.CanScreenLogits(screen, 0) || r.CanScreenLogits(screen, headScreenInputs+1) || r.CanScreenLogits(nil, 1) {
		t.Error("accepted an unsupported pass")
	}
	if err := screen.Close(); err != nil {
		t.Fatal(err)
	}
	if r.CanScreenLogits(screen, 1) || screen.Close() != nil {
		t.Error("a closed screen is still in use")
	}
}
