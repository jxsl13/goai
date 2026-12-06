package gguf

import "testing"

func TestKQuantNEONPrefillMatchesPortable(t *testing.T) {
	if !nativeLittleEndian {
		t.Skip("requires little-endian Arm64")
	}
	checkKQuantNativePrefill(t, quantDecodeExactNEON)
}
