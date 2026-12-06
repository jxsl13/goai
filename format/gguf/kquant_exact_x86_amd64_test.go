package gguf

import "testing"

func TestKQuantX86PrefillMatchesPortable(t *testing.T) {
	if !rawBF16AVX2Available && !rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available {
		t.Skip("requires qualified AVX2 or AVX-512")
	}
	checkKQuantNativePrefill(t, quantDecodeExactNative)
}
