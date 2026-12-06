package gguf

import (
	"os"
	"testing"
)

func TestBF16AMDContiguousAVX512Dispatch(t *testing.T) {
	if os.Getenv("GOAI_EXPECT_AMD_AVX512") == "1" && !rawBF16ContiguousAVX512Available {
		t.Fatal("the AMD AVX-512 CPU path was expected")
	}
}
