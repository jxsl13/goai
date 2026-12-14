package gguf

import (
	"bytes"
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
