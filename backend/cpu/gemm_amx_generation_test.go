//go:build darwin && arm64 && goexperiment.simd

package cpu

import (
	"math"
	"syscall"
	"testing"
)

func TestAMXQuadLoadSupport(t *testing.T) {
	for _, brand := range []string{"Apple M2", "Apple M3"} {
		for _, suffix := range []string{"", " Pro", " Max", " Ultra"} {
			if !supportsAMXQuadLoads(brand + suffix) {
				t.Errorf("quad loads disabled for %q", brand+suffix)
			}
		}
	}
	for _, brand := range []string{"", "Apple M1", "Apple M1 Ultra", "Apple M4",
		"Apple M10", "Apple M1 (Virtual)", "Apple M2 Pro (Virtual)", "Apple M3 Pro extra"} {
		if supportsAMXQuadLoads(brand) {
			t.Errorf("unexpected raw AMX for %q", brand)
		}
	}
}

func TestGemmF32NativeDispatch(t *testing.T) {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	wantAMX := err == nil && supportsAMXQuadLoads(brand)
	if got := gemmF32AMX != nil; got != wantAMX {
		t.Fatalf("brand %q, raw AMX registered = %t, want %t", brand, got, wantAMX)
	}
	t.Logf("brand %q, raw AMX registered = %t", brand, wantAMX)
	const m, k, n = 65, 33, 63
	a, b := make([]float32, m*k), make([]float32, k*n)
	for i := range a {
		a[i] = float32(i%19-9) / 8
	}
	for i := range b {
		b[i] = float32(i%13-6) / 16
	}
	c := make([]float32, m*n)
	for i := range c {
		c[i] = float32(math.NaN())
	}
	gemmF32(a, b, c, m, k, n)
	checkTolerance(t, c, gemmF32Ref(a, b, m, k, n), k)
}
