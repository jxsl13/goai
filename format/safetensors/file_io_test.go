package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A zero-offset prefix is contiguous but may share a larger allocation.
// Compare native output with the portable little-endian encoder.
func TestSaveLogicalViews(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		raw := tensor.New(dt, tensor.Shape{6, 37})
		for i := range raw.Numel() {
			raw.SetF64(float64(i-93)/64, i/37, i%37)
		}
		for _, bounds := range [][2]int{{0, 3}, {1, 4}, {0, 0}, {6, 6}} {
			v, err := raw.Slice(0, bounds[0], bounds[1])
			if err != nil {
				t.Fatal(err)
			}
			var data, expected bytes.Buffer
			if err := Save(&data, map[string]*tensor.Tensor{"view": v}, nil); err != nil {
				t.Fatal(err)
			}
			if err := writeConverted(&expected, v); err != nil {
				t.Fatal(err)
			}
			payload := data.Bytes()[8+binary.LittleEndian.Uint64(data.Bytes()):]
			if !bytes.Equal(payload, expected.Bytes()) || len(payload) != v.Numel()*dt.Size() {
				t.Fatalf("%v %v wrong payload length or contents: %d bytes", dt, bounds, len(payload))
			}
		}
	}
}

type shortCheckpointWriter struct{ remaining int }

func (w *shortCheckpointWriter) Write(p []byte) (int, error) {
	w.remaining--
	if w.remaining == 0 {
		return len(p) - 1, nil
	}
	return len(p), nil
}

func TestSaveShortWrite(t *testing.T) {
	for i := 1; i <= 3; i++ {
		err := Save(&shortCheckpointWriter{i}, map[string]*tensor.Tensor{"x": tensor.Ones(tensor.F32, tensor.Shape{3})}, nil)
		if !errors.Is(err, io.ErrShortWrite) {
			t.Fatalf("write %d: %v", i, err)
		}
	}
}

// Cross a batch boundary, interleave a widening dtype and include a
// large odd-length range so that the last worker has a short tail.
func TestCheckpointFileRanges(t *testing.T) {
	header := map[string]entry{}
	var data bytes.Buffer
	add := func(name, dt string, n, size int) {
		begin := data.Len()
		for j := range n * size {
			data.WriteByte(byte(j + len(header)))
		}
		header[name] = entry{Dtype: dt, Shape: []int{n}, DataOffsets: [2]int{begin, data.Len()}}
	}
	for i := range 70 {
		add(fmt.Sprintf("p%d", i), "BF16", 9, 2)
	}
	add("empty", "F16", 0, 2)
	add("large", "F64", 3*readGrain/8+7, 8)
	add("wide", "U8", 31, 1)
	add("last", "F32", 19, 4)
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	file = append(file, h...)
	file = append(file, data.Bytes()...)
	want, _, err := Load(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "ranges.safetensors")
	if err := os.WriteFile(path, file, 0600); err != nil {
		t.Fatal(err)
	}
	got, _, err := LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d entries want %d", len(got), len(want))
	}
	for k, x := range want {
		dt, err := dtypeName(x.Dtype())
		if err != nil {
			t.Fatal(err)
		}
		if got[k] == nil || got[k].Dtype() != x.Dtype() || !bytes.Equal(verbatimStorageBytes(x, dt), verbatimStorageBytes(got[k], dt)) {
			t.Fatalf("mismatch for %s", k)
		}
	}
	single, err := LoadTensor(path, "large")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(verbatimStorageBytes(single, "F64"), verbatimStorageBytes(want["large"], "F64")) {
		t.Fatal("partial load differs")
	}
	for _, bad := range [][]byte{file[:len(file)-1], append(file, 0)} {
		if err := os.WriteFile(path, bad, 0600); err != nil {
			t.Fatal(err)
		}
		if _, _, err := LoadFile(path); err == nil {
			t.Fatal("accepted malformed payload")
		}
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := readRanges(f, appendRanges(nil, "short", make([]byte, 3*readGrain), int64(len(file)-7))); !errors.Is(err, io.EOF) {
		t.Fatalf("short positional read: %v", err)
	}
}
