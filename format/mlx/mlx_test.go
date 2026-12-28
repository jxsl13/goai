package mlx

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

type fileTensor struct {
	dtype string
	shape []int
	data  []byte
}

func writeCheckpoint(t testing.TB, cfg map[string]any, ts map[string]fileTensor) string {
	t.Helper()
	dir := t.TempDir()
	js, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), js, 0o644); err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(ts))
	for n := range ts {
		names = append(names, n)
	}
	sort.Strings(names)
	hdr := map[string]any{"__metadata__": map[string]string{"format": "mlx"}}
	var body []byte
	for _, n := range names {
		e := ts[n]
		hdr[n] = map[string]any{"dtype": e.dtype, "shape": e.shape, "data_offsets": []int{len(body), len(body) + len(e.data)}}
		body = append(body, e.data...)
	}
	h, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := append(binary.LittleEndian.AppendUint64(nil, uint64(len(h))), h...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), append(out, body...), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

var q4 = map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "mode": "affine"}}

// quantized returns MLX's three tensors for a [2, 128] matrix: codes, then
// per-group scales and biases with distinct values.
func quantized() map[string]fileTensor {
	codes := make([]byte, 2*16*4)
	for i := range codes {
		codes[i] = byte(i*37 + 11)
	}
	bf := func(vals ...uint16) []byte {
		var b []byte
		for _, v := range vals {
			b = binary.LittleEndian.AppendUint16(b, v)
		}
		return b
	}
	return map[string]fileTensor{
		"layer.weight": {"U32", []int{2, 16}, codes},
		"layer.scales": {"BF16", []int{2, 2}, bf(0x3f80, 0x4000, 0x4040, 0x4080)}, // 1, 2, 3, 4
		"layer.biases": {"BF16", []int{2, 2}, bf(0xbf80, 0xc000, 0xc040, 0xc080)}, // -1 … -4
	}
}

func TestOpenFoldsQuantizedTriples(t *testing.T) {
	ts := quantized()
	ts["norm.weight"] = fileTensor{"F32", []int{2}, []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40}}
	ck, err := Open(writeCheckpoint(t, q4, ts))
	if err != nil {
		t.Fatal(err)
	}
	if len(ck.Tensors) != 2 {
		t.Fatalf("got %d tensors, want the folded matrix and the norm", len(ck.Tensors))
	}
	w := ck.Tensors["layer.weight"]
	if w.GGType != uint32(gguf.MLX4) || len(w.Shape) != 2 || w.Shape[0] != 2 || w.Shape[1] != 128 {
		t.Fatalf("matrix type %d shape %v, want MLX4 [2 128]", w.GGType, w.Shape)
	}
	codes, scales, biases := ts["layer.weight"].data, ts["layer.scales"].data, ts["layer.biases"].data
	for g := range 4 {
		blk := w.Data[g*36 : (g+1)*36]
		if !bytes.Equal(blk[0:2], scales[2*g:2*g+2]) || !bytes.Equal(blk[2:4], biases[2*g:2*g+2]) || !bytes.Equal(blk[4:], codes[32*g:32*g+32]) {
			t.Fatalf("block %d = %x", g, blk)
		}
	}
	// Element 1 of the first word is its second nibble: scale 1, bias -1.
	vals, err := w.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	if got, want := vals.Storage().F32()[1], float32(codes[0]>>4)-1; got != want {
		t.Fatalf("element 1 = %v, want %v", got, want)
	}
	if n := ck.Tensors["norm.weight"]; n.GGType != uint32(gguf.F32) || len(n.Data) != 8 {
		t.Fatalf("norm read as type %d with %d bytes", n.GGType, len(n.Data))
	}
}

// A module quantized with 8 bits is decoded to F32 (w = scale*q + bias, the
// first code in the low byte of each word), and a stack of matrices keeps its
// leading dimension with its groups in row order.
func TestOpenPerModuleBitsAndStacks(t *testing.T) {
	ts := quantized()
	codes8 := make([]byte, 16*4) // one row of one 8-bit group
	for i := range codes8 {
		codes8[i] = byte(3 * i)
	}
	ts["router.weight"] = fileTensor{"U32", []int{1, 16}, codes8}
	ts["router.scales"] = fileTensor{"BF16", []int{1, 1}, []byte{0x00, 0x3f}} // 0.5
	ts["router.biases"] = fileTensor{"BF16", []int{1, 1}, []byte{0x80, 0xbf}} // -1
	stack := quantized()
	for _, part := range []string{"weight", "scales", "biases"} {
		e := stack["layer."+part]
		e.shape = append([]int{1}, e.shape...)
		ts["experts."+part] = e
	}
	cfg := map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "router": map[string]any{"group_size": 64, "bits": 8}, "norm": false}}
	ck, err := Open(writeCheckpoint(t, cfg, ts))
	if err != nil {
		t.Fatal(err)
	}
	r := ck.Tensors["router.weight"]
	if r.GGType != uint32(gguf.F32) || len(r.Shape) != 2 || r.Shape[0] != 1 || r.Shape[1] != 64 || len(r.Data) != 256 {
		t.Fatalf("router type %d shape %v with %d bytes, want F32 [1 64]", r.GGType, r.Shape, len(r.Data))
	}
	for i := range 64 {
		if got, want := math.Float32frombits(binary.LittleEndian.Uint32(r.Data[4*i:])), 0.5*float32(3*i)-1; got != want {
			t.Fatalf("router element %d = %v, want %v", i, got, want)
		}
	}
	e, flat := ck.Tensors["experts.weight"], ck.Tensors["layer.weight"]
	if e.GGType != uint32(gguf.MLX4) || len(e.Shape) != 3 || e.Shape[0] != 1 || e.Shape[1] != 2 || e.Shape[2] != 128 || !bytes.Equal(e.Data, flat.Data) {
		t.Fatalf("stack type %d shape %v, want MLX4 [1 2 128] holding the matrix's blocks", e.GGType, e.Shape)
	}
}

// A long bank covers both disjoint and overlapping copies in the same
// allocation, including the final group whose codes already sit in place.
func TestOpenPackedExpertGroups(t *testing.T) {
	const experts, rows, groups = 3, 5, 7
	n := experts * rows * groups
	payload := func(size int, salt byte) []byte {
		data := make([]byte, size)
		for i := range data {
			data[i] = byte(i*37+i/32) + salt
		}
		return data
	}
	codes, scales, biases := payload(32*n, 1), payload(2*n, 2), payload(2*n, 3)
	dir := writeCheckpoint(t, q4, map[string]fileTensor{
		"experts.weight": {"U32", []int{experts, rows, 8 * groups}, codes},
		"experts.scales": {"BF16", []int{experts, rows, groups}, scales},
		"experts.biases": {"BF16", []int{experts, rows, groups}, biases},
	})
	ck, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	got := ck.Tensors["experts.weight"].Data
	if len(got) != n*blockBytes {
		t.Fatalf("got %d bytes, want %d", len(got), n*blockBytes)
	}
	for i := range n {
		block := got[i*blockBytes:][:blockBytes]
		if !bytes.Equal(block[:2], scales[i*2:][:2]) || !bytes.Equal(block[2:4], biases[i*2:][:2]) || !bytes.Equal(block[4:], codes[i*32:][:32]) {
			t.Fatalf("group %d differs from checkpoint", i)
		}
	}
}

// BenchmarkOpenMLX4 measures reading and folding the three arrays of
// an expert bank. Create the file outside the timed interval.
func BenchmarkOpenMLX4(b *testing.B) {
	const experts, rows, groups = 8, 512, 32
	const n = experts * rows * groups
	dir := writeCheckpoint(b, q4, map[string]fileTensor{
		"experts.weight": {"U32", []int{experts, rows, 8 * groups}, make([]byte, 32*n)},
		"experts.scales": {"BF16", []int{experts, rows, groups}, make([]byte, 2*n)},
		"experts.biases": {"BF16", []int{experts, rows, groups}, make([]byte, 2*n)},
	})
	b.ReportAllocs()
	b.SetBytes(n * blockBytes)
	for b.Loop() {
		ck, err := Open(dir)
		if err != nil {
			b.Fatal(err)
		}
		if got := len(ck.Tensors["experts.weight"].Data); got != n*blockBytes {
			b.Fatalf("got %d bytes, want %d", got, n*blockBytes)
		}
	}
}

// Keep the total output size of BenchmarkOpenMLX4, split across
// independent tensors so multiple reads can overlap.
func BenchmarkOpenMLX4Layers(b *testing.B) {
	const rows, groups = 512, 32
	const n = rows * groups
	ts := map[string]fileTensor{}
	for _, prefix := range []string{"a", "b", "c", "d", "e", "f", "g", "h"} {
		ts[prefix+".weight"] = fileTensor{"U32", []int{rows, 8 * groups}, make([]byte, 32*n)}
		ts[prefix+".scales"] = fileTensor{"BF16", []int{rows, groups}, make([]byte, 2*n)}
		ts[prefix+".biases"] = fileTensor{"BF16", []int{rows, groups}, make([]byte, 2*n)}
	}
	dir := writeCheckpoint(b, q4, ts)
	b.ReportAllocs()
	b.SetBytes(8 * n * blockBytes)
	for b.Loop() {
		ck, err := Open(dir)
		if err != nil {
			b.Fatal(err)
		}
		if len(ck.Tensors) != 8 {
			b.Fatalf("got %d layers", len(ck.Tensors))
		}
	}
}

func TestOpenShardedFilterOrder(t *testing.T) {
	// Keep the scales and biases on a different shard from their codes.
	ts := quantized()
	second := map[string]fileTensor{
		"layer.scales": ts["layer.scales"],
		"layer.biases": ts["layer.biases"],
		"a.weight":     {"BF16", []int{1}, []byte{1, 2}},
		"skip.weight":  {"I64", []int{1}, make([]byte, 8)},
	}
	delete(ts, "layer.scales")
	delete(ts, "layer.biases")
	ts["z.weight"] = fileTensor{"F32", []int{1}, []byte{3, 4, 5, 6}}
	dir := writeCheckpoint(t, q4, ts)
	other := writeCheckpoint(t, q4, second)
	if err := os.Rename(filepath.Join(other, "model.safetensors"), filepath.Join(dir, "second.safetensors")); err != nil {
		t.Fatal(err)
	}
	var seen []string
	ck, err := Open(dir, WithTensorFilter(func(name string) bool {
		seen = append(seen, name)
		return name != "skip.weight"
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(seen, []string{"a.weight", "layer.weight", "skip.weight", "z.weight"}) {
		t.Fatalf("filter order: %v", seen)
	}
	if len(ck.Tensors) != 3 ||
		!bytes.Equal(ck.Tensors["a.weight"].Data, second["a.weight"].data) ||
		!bytes.Equal(ck.Tensors["z.weight"].Data, ts["z.weight"].data) {
		t.Fatal("incorrect filtered tensors")
	}
	// Compare with a one-tensor file, which always takes the serial path.
	single, err := Open(writeCheckpoint(t, q4, quantized()))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(ck.Tensors["layer.weight"].Data, single.Tensors["layer.weight"].Data) {
		t.Fatal("sharded MLX4 data differs from the single-tensor checkpoint")
	}
}

func TestOpenFirstTensorError(t *testing.T) {
	ts := quantized()
	// The first error requires opening the codes before checking scales.
	// The second tensor can fail immediately.
	ts["layer.scales"] = fileTensor{"F32", []int{2, 2}, make([]byte, 16)}
	ts["z.weight"] = fileTensor{"I64", []int{1}, make([]byte, 8)}
	dir := writeCheckpoint(t, q4, ts)
	for range 10 {
		ck, err := Open(dir)
		if ck != nil || err == nil || !strings.Contains(err.Error(), "layer.weight scales") {
			t.Fatalf("expected first tensor error, got %v", err)
		}
	}
}

func TestOpenFilter(t *testing.T) {
	ts := quantized()
	ts["vision.weight"] = fileTensor{"I64", []int{1}, make([]byte, 8)}
	dir := writeCheckpoint(t, q4, ts)
	if _, err := Open(dir); err == nil || !strings.Contains(err.Error(), "I64") {
		t.Fatalf("unsupported type accepted: %v", err)
	}
	ck, err := Open(dir, WithTensorFilter(func(n string) bool { return !strings.HasPrefix(n, "vision.") }))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ck.Tensors["layer.weight"]; !ok || len(ck.Tensors) != 1 {
		t.Fatalf("filtered checkpoint holds %d tensors", len(ck.Tensors))
	}
}

func TestOpenRejects(t *testing.T) {
	cases := map[string]struct {
		cfg  map[string]any
		edit func(map[string]fileTensor)
	}{
		"8 bits":                        {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 8}}, nil},
		"group 32":                      {map[string]any{"quantization": map[string]any{"group_size": 32, "bits": 4}}, nil},
		"mxfp4":                         {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "mode": "mxfp4"}}, nil},
		"per layer without group":       {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "lm_head": map[string]any{"bits": 8}}}, nil},
		"per layer 3 bits":              {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "lm_head": map[string]any{"group_size": 64, "bits": 3}}}, nil},
		"per layer true":                {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "lm_head": true}}, nil},
		"quantized but marked float":    {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "layer": false}}, nil},
		"8-bit module with 4-bit words": {map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "layer": map[string]any{"group_size": 64, "bits": 8}}}, nil},
		"stack dims disagree": {q4, func(ts map[string]fileTensor) {
			for part, shape := range map[string][]int{"weight": {1, 2, 16}, "scales": {2, 1, 2}, "biases": {2, 1, 2}} {
				e := ts["layer."+part]
				e.shape = shape
				ts["layer."+part] = e
			}
		}},
		"8-bit words": {q4, func(ts map[string]fileTensor) {
			ts["layer.weight"] = fileTensor{"U32", []int{2, 32}, make([]byte, 2*32*4)}
		}},
		"scales without weight": {q4, func(ts map[string]fileTensor) {
			ts["other.scales"] = ts["layer.scales"]
		}},
		"missing biases": {q4, func(ts map[string]fileTensor) { delete(ts, "layer.biases") }},
		"short data": {q4, func(ts map[string]fileTensor) {
			e := ts["layer.scales"]
			e.data = e.data[:6]
			ts["layer.scales"] = e
		}},
	}
	for name, c := range cases {
		ts := quantized()
		if c.edit != nil {
			c.edit(ts)
		}
		if _, err := Open(writeCheckpoint(t, c.cfg, ts)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// The specific errors of checks that a later check would also catch.
func TestOpenRejectsWithReason(t *testing.T) {
	eight := func() map[string]fileTensor {
		ts := quantized()
		e := ts["layer.weight"]
		e.shape, e.data = []int{2, 32}, make([]byte, 2*32*4)
		ts["layer.weight"] = e
		return ts
	}
	stack := func() map[string]fileTensor {
		ts := quantized()
		for part, shape := range map[string][]int{"weight": {1, 2, 16}, "scales": {2, 1, 2}, "biases": {1, 2, 2}} {
			e := ts["layer."+part]
			e.shape = shape
			ts["layer."+part] = e
		}
		return ts
	}
	for _, c := range []struct {
		name string
		cfg  map[string]any
		ts   map[string]fileTensor
		want string
	}{
		{"marked float", map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 4, "layer": false}}, quantized(), "does not quantize it"},
		{"8-bit default", map[string]any{"quantization": map[string]any{"group_size": 64, "bits": 8}}, eight(), "bits 8, supported: [4]"},
		{"stack scales disagree", q4, stack(), "disagree"},
	} {
		if _, err := Open(writeCheckpoint(t, c.cfg, c.ts)); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error containing %q", c.name, err, c.want)
		}
	}
}

func TestOpenRejectsDataOutsideFile(t *testing.T) {
	dir := writeCheckpoint(t, q4, quantized())
	path := filepath.Join(dir, "model.safetensors")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Point layer.weight past the end of the file without changing the header length.
	n := binary.LittleEndian.Uint64(raw)
	hdr := string(raw[8 : 8+n])
	bad := strings.Replace(hdr, `"data_offsets":[16,144]`, `"data_offsets":[16,999]`, 1)
	if bad == hdr {
		t.Fatalf("weight offsets not found in %s", hdr)
	}
	if err := os.WriteFile(path, append(append(raw[:8:8], bad...), raw[8+n:]...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir); err == nil || !strings.Contains(err.Error(), "outside") {
		t.Fatalf("out-of-range data accepted: %v", err)
	}
}
