//go:build darwin && cgo

package metal

import (
	"testing"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestTouchDecodeResources(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	buf, err := NewDeviceBufferF32([]float32{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	weight, err := (Backend{}).UploadDecodeWeight(make([]byte, 4*64), qtF32, 4, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	for range 3 {
		if err := (Backend{}).TouchDecodeResources([]gpudecode.Buffer{buf}, []gpudecode.Weight{weight}); err != nil {
			t.Fatal(err)
		}
	}
	got := make([]float32, 3)
	if err := buf.DownloadF32(got); err != nil || got[0] != 1 || got[2] != 3 {
		t.Fatalf("touching changed the buffer: %v, %v", got, err)
	}
	if err := (Backend{}).TouchDecodeResources(nil, nil); err != nil {
		t.Fatal(err)
	}
}

// A weight type that the touch misses still starts late, without any error.
func TestTouchCoversEveryWeightType(t *testing.T) {
	var cell [4]byte
	h := func(i int) unsafe.Pointer { return unsafe.Pointer(&cell[i]) }
	streamed := &streamedExperts{}
	streamed.bank.weights = h(0)
	for _, tc := range []struct {
		weight gpudecode.Weight
		want   int
	}{
		{&ResidentQWeight{handle: h(0)}, 1},
		{&ResidentQGroup{handle: h(0)}, 1},
		{&mappedDecodeWeight{handle: h(0)}, 1},
		{&residentMoE{handles: [3]unsafe.Pointer{h(0), h(1), h(2)}}, 3},
		{&residentSiTUExperts{gateUp: &ResidentQWeight{handle: h(0)}, down: &ResidentQWeight{handle: h(1)}, parameters: &DeviceBuffer{handle: h(2)}}, 3},
		{&headScreen{plane: h(0)}, 1},
		{streamed, 1},
		{&ResidentQWeight{}, 0},
	} {
		if got := resourceHandles(nil, []gpudecode.Weight{tc.weight}); len(got) != tc.want {
			t.Errorf("%T: %d buffers, want %d", tc.weight, len(got), tc.want)
		}
	}
}
