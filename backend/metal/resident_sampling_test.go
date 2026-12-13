//go:build darwin && cgo

package metal

import (
	"testing"

	"github.com/jxsl13/goai/internal/simd"
)

func TestResidentTopPAmbiguousCutoffUsesExactSum(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	logits := make([]float32, 2048)
	logits[1] = -.7
	for i := range logits[2:] {
		logits[i+2] = -8.04
	}
	buffer, err := NewDeviceBufferF32(logits)
	if err != nil {
		t.Fatal(err)
	}
	defer buffer.Release()
	exact := simd.ExpSumScaledF32Exact(logits, 1, 0)
	p := 1 / exact
	indices, values := make([]int32, samplingCandidateLimit), make([]float32, samplingCandidateLimit)
	if count, _ := buffer.boundedNucleus(len(logits), 1, p, 0, indices, values); count != 0 {
		t.Fatal("certified an ambiguous cutoff")
	}
	count, peak, sum, err := buffer.TopPInto(len(logits), 1, p, indices, values)
	if err != nil || count == 0 || peak != 0 || sum != exact {
		t.Fatalf("exact fallback returned candidates=%d peak=%g sum=%g want sum=%g error=%v", count, peak, sum, exact, err)
	}
}
