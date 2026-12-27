//go:build darwin && cgo

package metal

import (
	"runtime"
	"testing"
	"unsafe"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mlxbank"
)

func TestMLX4SharedBanks(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const size = 4 * 256 * 256 / 64 * 36
	names := [3]string{"gate", "up", "down"}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: make(map[string]gguf.QuantTensor)}}
	for i, name := range names {
		data := mlxbank.Allocate(size)
		if i == 1 {
			data = make([]byte, size+1)[1:]
		}
		data[0] = byte(i + 1)
		raw.Tensors[name] = gguf.QuantTensor{Shape: []int{4, 256, 256}, GGType: qtMLX4, Data: data}
	}
	w, err := (Backend{}).MapDecodeMoEExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	runtime.GC()
	for i, h := range w.(*residentMoE).handles {
		view := (&DeviceBuffer{handle: h}).hostF32(1)
		ptr := (*byte)(unsafe.Pointer(&view[0]))
		data := raw.Tensors[names[i]].Data
		if (ptr == &data[0]) != (i != 1) || *ptr != data[0] {
			t.Fatalf("incorrect backing or contents for %s", names[i])
		}
	}
}
