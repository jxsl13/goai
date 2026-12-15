package nlp_test

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func direction(values ...float32) *tensor.Tensor {
	t := tensor.New(tensor.F32, tensor.Shape{len(values)})
	copy(t.Storage().F32(), values)
	return t
}

func writeControlVector(t testing.TB, tensors map[string]*tensor.Tensor) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cvec.gguf")
	if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "controlvector"}, Tensors: tensors}); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestReadControlVectorGGUF(t *testing.T) {
	path := writeControlVector(t, map[string]*tensor.Tensor{"direction.1": direction(1, 2), "direction.3": direction(-1, 0.5)})
	c, err := nlp.ReadControlVectorGGUF(path, 2)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(c.Directions) != "[[] [2 4] [] [-2 1]]" || c.Width() != 2 {
		t.Fatalf("directions %v", c.Directions)
	}
	for _, tc := range []struct {
		tensors map[string]*tensor.Tensor
		want    string
	}{
		{map[string]*tensor.Tensor{"direction.0": direction(1)}, "direction.0"},
		{map[string]*tensor.Tensor{"dir.1": direction(1)}, "not direction.N"},
		{map[string]*tensor.Tensor{"direction.1": direction(1), "direction.2": direction(1, 2)}, "has 2 values"},
		{map[string]*tensor.Tensor{"direction.1": tensor.New(tensor.F32, tensor.Shape{2, 2})}, "1-D F32"},
		{map[string]*tensor.Tensor{}, "no direction tensors"},
	} {
		if _, err := nlp.ControlVectorFromGGUF(tc.tensors, 1); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: %v, want %q", tc.tensors, err, tc.want)
		}
	}
}

func TestControlVectorAddAndRange(t *testing.T) {
	a := nlp.ControlVector{Directions: [][]float32{nil, {1, 1}}}
	if err := a.Add(nlp.ControlVector{Directions: [][]float32{nil, {1, 2}, nil, {3, 3}}}); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(a.Directions) != "[[] [2 3] [] [3 3]]" {
		t.Fatalf("sum %v", a.Directions)
	}
	if err := a.Add(nlp.ControlVector{Directions: [][]float32{nil, {1}}}); err == nil {
		t.Fatal("added vectors of different widths")
	}
	r := a.Range(2, 3)
	r.Directions[3][0] = 9
	if fmt.Sprint(r.Directions) != "[[] [] [] [9 3]]" || a.Directions[3][0] != 3 {
		t.Fatalf("range %v, source %v", r.Directions, a.Directions)
	}
}

func ExampleReadControlVectorGGUF() {
	dir, _ := os.MkdirTemp("", "cvec")
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "happy.gguf")
	_ = gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{"general.architecture": "controlvector"},
		Tensors: map[string]*tensor.Tensor{"direction.1": direction(0.5, -0.5)}})
	c, err := nlp.ReadControlVectorGGUF(path, 2)
	fmt.Println(c.Directions, err)
	// Output: [[] [1 -1]] <nil>
}

func ExampleControlVectorFromGGUF() {
	c, err := nlp.ControlVectorFromGGUF(map[string]*tensor.Tensor{"direction.2": direction(1, 2)}, 0.5)
	fmt.Println(c.Directions, err)
	// Output: [[] [] [0.5 1]] <nil>
}

func ExampleControlVector_Add() {
	c := nlp.ControlVector{Directions: [][]float32{nil, {1, 0}}}
	_ = c.Add(nlp.ControlVector{Directions: [][]float32{nil, {0, 1}}})
	fmt.Println(c.Directions)
	// Output: [[] [1 1]]
}

func ExampleControlVector_Range() {
	c := nlp.ControlVector{Directions: [][]float32{nil, {1}, {2}, {3}}}
	fmt.Println(c.Range(2, 2).Directions)
	// Output: [[] [] [2] []]
}

func ExampleControlVector_Width() {
	fmt.Println(nlp.ControlVector{Directions: [][]float32{nil, {1, 2, 3}}}.Width())
	// Output: 3
}

func TestControlVectorView(t *testing.T) {
	for _, start := range []int{0, 1} {
		view, err := direction(1, 2, 3, 4).Slice(0, start, start+2)
		if err != nil {
			t.Fatal(err)
		}
		got, err := nlp.ControlVectorFromGGUF(map[string]*tensor.Tensor{"direction.1": view}, 1)
		if err != nil || got.Width() != 2 || got.Directions[1][0] != float32(start+1) {
			t.Fatalf("view at %d: %v, %v", start, got, err)
		}
	}
	if _, err := nlp.ControlVectorFromGGUF(map[string]*tensor.Tensor{"direction.65536": direction(1)}, 1); err == nil {
		t.Fatal("accepted oversized layer index")
	}
}

func TestControlVectorStoredType(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "control-*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	model := &gguf.File{Tensors: map[string]*tensor.Tensor{"direction.1": direction(1, 2)}}
	err = gguf.WriteQuantized(f, model, map[string]gguf.QuantType{"direction.1": gguf.F16})
	closeErr := f.Close()
	if err != nil || closeErr != nil {
		t.Fatal(err, closeErr)
	}
	if _, err := nlp.ReadControlVectorGGUF(f.Name(), 1); err == nil {
		t.Fatal("accepted a stored F16 direction")
	}
}

func TestControlVectorAddRejectsRaggedInput(t *testing.T) {
	a := nlp.ControlVector{Directions: [][]float32{nil, {1, 2}, {3, 4}}}
	b := nlp.ControlVector{Directions: [][]float32{nil, {1, 2}, {1, 2, 3}}}
	if err := a.Add(b); err == nil || a.Directions[1][0] != 1 {
		t.Fatal("ragged input changed the destination")
	}
}
