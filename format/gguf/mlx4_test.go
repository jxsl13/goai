package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// mlx4Block builds one block from a scale, a bias and 64 codes in 0..15.
func mlx4Block(scale, bias float32, codes []byte) []byte {
	blk := make([]byte, mlx4BlockSize)
	binary.LittleEndian.PutUint16(blk[0:], bf16Bits(scale))
	binary.LittleEndian.PutUint16(blk[2:], bf16Bits(bias))
	for i := range 32 {
		blk[4+i] = codes[2*i] | codes[2*i+1]<<4
	}
	return blk
}

func TestMLX4DecodesAffineGroups(t *testing.T) {
	codes := make([]byte, 64)
	for i := range codes {
		codes[i] = byte(i % 16)
	}
	// 0.5 and -3 are exact in bfloat16, so every weight is exact.
	raw := append(mlx4Block(0.5, -3, codes), mlx4Block(-0.25, 1, codes)...)
	got, err := Dequantize(raw, MLX4, 128)
	if err != nil {
		t.Fatal(err)
	}
	vals := got.Storage().F32()
	for i, q := range codes {
		if want := 0.5*float32(q) - 3; vals[i] != want {
			t.Fatalf("block 0 element %d = %v, want %v", i, vals[i], want)
		}
		if want := -0.25*float32(q) + 1; vals[64+i] != want {
			t.Fatalf("block 1 element %d = %v, want %v", i, vals[64+i], want)
		}
	}
}

func TestMLX4RowDotMatchesDecode(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 1))
	const n, k = 9, 256
	w := make([]float32, n*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	raw, err := Quantize(tensor.FromFloat32(tensor.Shape{n, k}, w), MLX4)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != n*k/64*36 {
		t.Fatalf("encoded %d bytes, want %d", len(raw), n*k/64*36)
	}
	dec, err := Dequantize(raw, MLX4, n*k)
	if err != nil {
		t.Fatal(err)
	}
	wq := dec.Storage().F32()
	var maxErr float64
	for i := range w {
		maxErr = max(maxErr, math.Abs(float64(w[i]-wq[i])))
	}
	if maxErr > 0.6 { // half a step for a range of about 8 over 15 steps, plus bfloat16 rounding
		t.Fatalf("largest encode error %.3f", maxErr)
	}

	x := make([]float32, k)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	rowBytes := k / 64 * 36
	for r := range n {
		var want float64
		for c := range k {
			want += float64(x[c]) * float64(wq[r*k+c])
		}
		got := dotMLX4Row(x, raw[r*rowBytes:(r+1)*rowBytes], k)
		if math.Abs(got-want) > 1e-3*(1+math.Abs(want)) {
			t.Fatalf("row %d dot %v, decode %v", r, got, want)
		}
	}

	out, err := QMatMul(tensor.FromFloat32(tensor.Shape{1, k}, x), raw, MLX4, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for r, v := range out.Storage().F32() {
		want := dotMLX4Row(x, raw[r*rowBytes:(r+1)*rowBytes], k)
		if math.Abs(float64(v)-want) > 1e-4*(1+math.Abs(want)) {
			t.Fatalf("QMatMul row %d = %v, want %v", r, v, want)
		}
	}
}

func TestMLX4RejectedInGGUFFiles(t *testing.T) {
	f := &File{Metadata: map[string]any{}, Tensors: map[string]*tensor.Tensor{
		"w": tensor.FromFloat32(tensor.Shape{1, 64}, make([]float32, 64)),
	}}
	var buf bytes.Buffer
	if err := WriteQuantized(&buf, f, map[string]QuantType{"w": MLX4}); err == nil || !strings.Contains(err.Error(), "MLX4") {
		t.Fatalf("writer stored MLX4: %v", err)
	}
	buf.Reset()
	if err := WriteQuantized(&buf, f, map[string]QuantType{"w": Q8_0}); err != nil {
		t.Fatal(err)
	}
	data := buf.Bytes()
	// Retag the one tensor's type field in the header from Q8_0 to MLX4.
	name := []byte{1, 0, 0, 0, 0, 0, 0, 0, 'w'}
	at := bytes.Index(data, name)
	if at < 0 {
		t.Fatal("tensor entry not found")
	}
	typeAt := at + len(name) + 4 + 2*8 // ndims, then two dims
	if got := binary.LittleEndian.Uint32(data[typeAt:]); got != tQ8_0 {
		t.Fatalf("type field holds %d, want Q8_0", got)
	}
	binary.LittleEndian.PutUint32(data[typeAt:], tMLX4)
	if _, err := Read(bytes.NewReader(data)); err == nil || !strings.Contains(err.Error(), "MLX4") {
		t.Fatalf("reader accepted MLX4: %v", err)
	}
}

func TestBF16BitsRoundsToNearestEven(t *testing.T) {
	for _, c := range []struct {
		in   float32
		want float32
	}{
		{1 + 3.0/512, 1 + 1.0/128}, // above halfway: up
		{1 + 1.0/512, 1},           // below halfway: down
		{1 + 1.0/256, 1},           // halfway, even neighbour below
		{1 + 3.0/256, 1 + 2.0/128}, // halfway, even neighbour above
		{-3, -3},
	} {
		if got := math.Float32frombits(uint32(bf16Bits(c.in)) << 16); got != c.want {
			t.Errorf("bf16(%v) = %v, want %v", c.in, got, c.want)
		}
	}
}
