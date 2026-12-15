package gguf

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func TestFingerprintTracksHeaderAndTensorDataAcrossLoadModes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.gguf")
	payload, err := os.ReadFile("testdata/sample.gguf")
	if err != nil {
		t.Fatal(err)
	}
	read := func(data []byte, mode LoadMode) [32]byte {
		t.Helper()
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		raw, err := OpenRawModel(path, mode)
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		fingerprint, err := raw.Fingerprint()
		if err != nil {
			t.Fatal(err)
		}
		return fingerprint
	}
	base := read(payload, LoadAuto)
	if read(payload, LoadBuffered) != base {
		t.Fatal("buffered and mapped fingerprints differ")
	}
	header := bytes.Replace(payload, []byte("goai-test"), []byte("goai-rest"), 1)
	if read(header, LoadAuto) == base {
		t.Fatal("metadata mutation did not change the cache identity")
	}
	data := bytes.Clone(payload)
	data[len(data)-1] ^= 1
	if read(data, LoadBuffered) == base {
		t.Fatal("weight mutation did not change the cache identity")
	}
}

func BenchmarkFingerprint(b *testing.B) {
	data := make([]byte, 4<<20)
	path := filepath.Join(b.TempDir(), "weights")
	if err := os.WriteFile(path, data, 0600); err != nil {
		b.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		b.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		part fingerprintPart
	}{
		{"mapped", fingerprintPart{mapped: data, dataOffset: 64 << 10}},
		{"buffered", fingerprintPart{path: path, info: info, dataOffset: 64 << 10}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			h := RawFileHandle{owner: &rawFileOwner{parts: []fingerprintPart{tc.part}}}
			b.ReportAllocs()
			b.SetBytes(2<<20 + tc.part.dataOffset)
			for b.Loop() {
				if _, err := h.Fingerprint(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestFingerprintSampleBoundaries(t *testing.T) {
	const offset = 37
	const sample = 1 << 20
	data := make([]byte, offset+2*sample+1)
	for i := range data {
		data[i] = byte(i)
	}
	path := filepath.Join(t.TempDir(), "weights")
	for _, size := range []int{offset, offset + sample - 1, offset + 2*sample - 1, offset + 2*sample, len(data)} {
		payload := data[:size]
		if err := os.WriteFile(path, payload, 0600); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		mapped := fingerprintPart{mapped: payload, dataOffset: offset}
		buffered := fingerprintPart{path: path, info: info, dataOffset: offset}
		// These inputs cover the whole file except for one byte in the largest case.
		want := sha256.New()
		for _, part := range [][]byte{payload, []byte("last")} {
			header := binary.LittleEndian.AppendUint64(nil, uint64(len(part)))
			header = binary.LittleEndian.AppendUint64(header, uint64(min(len(part), offset)))
			want.Write(header)
			if len(part) == len(data) {
				want.Write(part[:offset+sample])
				want.Write(part[offset+sample+1:])
			} else {
				want.Write(part)
			}
		}
		for _, first := range []fingerprintPart{mapped, buffered} {
			h := RawFileHandle{owner: &rawFileOwner{parts: []fingerprintPart{first, {mapped: []byte("last"), dataOffset: 4}}}}
			got, err := h.Fingerprint()
			if err != nil || !bytes.Equal(got[:], want.Sum(nil)) {
				t.Fatalf("size %d mapped %t: %x, %v", size, first.mapped != nil, got, err)
			}
		}
	}
}

func TestFingerprintShortRead(t *testing.T) {
	f, err := os.CreateTemp(t.TempDir(), "short")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	d := fingerprintHash{Hash: sha256.New()}
	if err := d.writeRange(f, 0, 1); err == nil {
		t.Fatal("accepted a truncated sample")
	}
}
