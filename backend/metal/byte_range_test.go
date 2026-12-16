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

func TestRecorderBlitByteRanges(t *testing.T) {
	if !Available() {
		t.Skip("no Metal device")
	}
	b, err := newZeroDeviceBuffer(32, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	src := []byte{0, 1, 2, 3, 128, 255, 42, 99}
	if err := b.UploadBytesRange(4, src); err != nil {
		t.Fatal(err)
	}
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	for _, tc := range []struct{ from, to, n int }{{1, 16, 8}, {4, 17, 8}, {4, 16, 7}, {4, 28, 8}} {
		if err := r.Blit(b, tc.from, b, tc.to, tc.n); err == nil {
			t.Fatalf("accepted invalid byte copy %+v", tc)
		}
	}
	if err := r.Blit(b, 4, b, 16, len(src)); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	got := make([]byte, b.ByteLen())
	if err := b.DownloadBytesRange(0, got); err != nil {
		t.Fatal(err)
	}
	want := make([]byte, len(got))
	copy(want[4:], src)
	copy(want[16:], src)
	if !bytes.Equal(got, want) {
		t.Fatalf("byte copy = %v, want %v", got, want)
	}
}
