//go:build darwin && cgo

package metal

import (
	"bytes"
	"testing"
)

func TestDeviceBufferByteRanges(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	b, err := NewDeviceBufferF16Zeros(16)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	src := []byte{1, 2, 3, 4, 5, 6, 7}
	if err := b.UploadBytesRange(9, src); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, b.ByteLen())
	if err := b.DownloadBytesRange(0, got); err != nil {
		t.Fatal(err)
	}
	want := make([]byte, 32)
	copy(want[9:], src)
	if !bytes.Equal(got, want) {
		t.Fatalf("bytes = %v, want %v", got, want)
	}
	part := make([]byte, 3)
	if err := b.DownloadBytesRange(10, part); err != nil || !bytes.Equal(part, src[1:4]) {
		t.Fatalf("range = %v, %v", part, err)
	}
	for _, c := range []struct{ off, n int }{{-1, 1}, {31, 2}, {33, 0}} {
		if b.UploadBytesRange(c.off, make([]byte, c.n)) == nil || b.DownloadBytesRange(c.off, make([]byte, c.n)) == nil {
			t.Fatalf("range %d+%d accepted", c.off, c.n)
		}
	}
}
