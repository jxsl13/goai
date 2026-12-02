//go:build darwin && arm64 && goexperiment.simd

package cpu

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"syscall"
	"testing"
)

type gemmAMXTileFunc func(apack, bpack, c *float32, k, ldc int)

func TestAppleAMXGenerationClassification(t *testing.T) {
	tests := []struct {
		brand string
		want  amxGeneration
	}{
		{"Apple M1", amxGenerationM1},
		{"Apple M1 (Virtual)", amxGenerationM1},
		{"Apple M2 Pro (Virtual)", amxGenerationUnsupported},
		{"Apple M1 Pro", amxGenerationM1},
		{"Apple M1 Max", amxGenerationM1},
		{"Apple M1 Ultra", amxGenerationM1},
		{"Apple M2", amxGenerationM2},
		{"Apple M2 Pro", amxGenerationM2},
		{"Apple M2 Max", amxGenerationM2},
		{"Apple M2 Ultra", amxGenerationM2},
		{"Apple M3", amxGenerationM3},
		{"Apple M3 Pro", amxGenerationM3},
		{"Apple M3 Max", amxGenerationM3},
		{"Apple M3 Ultra", amxGenerationM3},
		{"", amxGenerationUnsupported},
		{"Unknown", amxGenerationUnsupported},
		{"Apple M10", amxGenerationUnsupported},
		{"Apple M10 Pro", amxGenerationUnsupported},
		{"Apple M1Pro", amxGenerationUnsupported},
		{"Apple M1 Pro extra", amxGenerationUnsupported},
		{"CPU Apple M2", amxGenerationUnsupported},
		{"Apple M4", amxGenerationUnsupported},
		{"Apple M4 Ultra", amxGenerationUnsupported},
	}
	for _, tc := range tests {
		t.Run(tc.brand, func(t *testing.T) {
			if got := classifyAppleAMXGeneration(tc.brand); got != tc.want {
				t.Fatalf("classifyAppleAMXGeneration(%q) = %s, want %s", tc.brand, got, tc.want)
			}
			width, ok := amxLoadWidthForGeneration(tc.want)
			switch tc.want {
			case amxGenerationM1:
				if !ok || width != amxLoadPair {
					t.Fatalf("M1 load selection = (%d, %v), want pair", width, ok)
				}
			case amxGenerationM2, amxGenerationM3:
				if !ok || width != amxLoadQuad {
					t.Fatalf("%s load selection = (%d, %v), want quad", tc.want, width, ok)
				}
			default:
				if ok {
					t.Fatalf("unsupported generation unexpectedly selected load width %d", width)
				}
			}
		})
	}

	wantErr := errors.New("sysctl failed")
	brand, generation := detectAppleAMXGeneration(func(key string) (string, error) {
		if key != "machdep.cpu.brand_string" {
			t.Fatalf("unexpected sysctl key %q", key)
		}
		return "Apple M2 Pro", wantErr
	})
	if brand != "" || generation != amxGenerationUnsupported {
		t.Fatalf("sysctl error classified as brand=%q generation=%s", brand, generation)
	}
}

func requireAppleAMX(t *testing.T) amxGeneration {
	t.Helper()
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	if err != nil {
		if amxHostBrand != "" || amxHostGeneration != amxGenerationUnsupported || gemmF32AMX != nil {
			t.Fatalf("sysctl failed but initialized AMX state is brand=%q generation=%s registered=%v", amxHostBrand, amxHostGeneration, gemmF32AMX != nil)
		}
		t.Logf("AMX provenance: brand sysctl failed: %v", err)
		t.Skip("raw AMX unavailable on this host")
	}
	want := classifyAppleAMXGeneration(brand)
	t.Logf("AMX provenance: brand=%q generation=%s", brand, want)
	if amxHostBrand != brand || amxHostGeneration != want {
		t.Fatalf("initialized AMX state brand=%q generation=%s, live state brand=%q generation=%s", amxHostBrand, amxHostGeneration, brand, want)
	}
	if want == amxGenerationUnsupported {
		if gemmF32AMX != nil {
			t.Fatal("unsupported live host registered raw AMX")
		}
		t.Skip("raw AMX unavailable on this host")
	}
	if gemmF32AMX == nil {
		t.Fatalf("supported live %s host did not register raw AMX", want)
	}
	return want
}

func gemmAMXTestInputs(m, k, n, variant int) ([]float32, []float32) {
	a := make([]float32, m*k)
	b := make([]float32, k*n)
	for i := 0; i < m; i++ {
		for p := 0; p < k; p++ {
			a[i*k+p] = float32((i*5+p*3+variant*7)%17-8) / 16
		}
	}
	for p := 0; p < k; p++ {
		for j := 0; j < n; j++ {
			b[p*n+j] = float32((p*7+j*5+variant*11+1)%19-9) / 32
		}
	}
	return a, b
}

func packGemmAMXTestTile(a, b []float32, k int) ([]float32, []float32) {
	apBuf := make([]float32, k*32+64)
	bpBuf := make([]float32, k*32+64)
	ap := alignedF32(apBuf, k*32)
	bp := alignedF32(bpBuf, k*32)
	for r := 0; r < 32; r++ {
		for p := 0; p < k; p++ {
			ap[p*32+r] = a[r*k+p]
		}
	}
	for p := 0; p < k; p++ {
		copy(bp[p*32:p*32+32], b[p*32:p*32+32])
	}
	return ap, bp
}

func runGemmAMXTestTile(t *testing.T, tile gemmAMXTileFunc, ap, bp []float32, k, ldc int, fill float32) []float32 {
	t.Helper()
	c := make([]float32, 32*ldc)
	for i := range c {
		c[i] = fill
	}
	tile(&ap[0], &bp[0], &c[0], k, ldc)
	return c
}

func contiguousGemmAMXTile(c []float32, ldc int) []float32 {
	got := make([]float32, 32*32)
	for i := 0; i < 32; i++ {
		copy(got[i*32:(i+1)*32], c[i*ldc:i*ldc+32])
	}
	return got
}

func checkGemmAMXPadding(t *testing.T, c []float32, ldc int, fill float32) {
	t.Helper()
	want := math.Float32bits(fill)
	for i := 0; i < 32; i++ {
		for j := 32; j < ldc; j++ {
			if got := math.Float32bits(c[i*ldc+j]); got != want {
				t.Fatalf("padding [%d,%d] changed: bits %#x want %#x", i, j, got, want)
			}
		}
	}
}

func checkGemmAMXBitIdentity(t *testing.T, pair, quad []float32) {
	t.Helper()
	if len(pair) != len(quad) {
		t.Fatalf("pair/quad length mismatch: %d vs %d", len(pair), len(quad))
	}
	for i := range pair {
		pb, qb := math.Float32bits(pair[i]), math.Float32bits(quad[i])
		if pb != qb {
			t.Fatalf("pair/quad output %d differs: pair=%v (%#x), quad=%v (%#x)", i, pair[i], pb, quad[i], qb)
		}
	}
}

func equalGemmAMXFloat32Bits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func TestGemmAMXPairAndQuadTiles(t *testing.T) {
	generation := requireAppleAMX(t)
	ks := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129}
	const ldc = 37
	poison := math.Float32frombits(0x7fc0beef)
	for _, k := range ks {
		t.Run(fmt.Sprintf("k_%03d", k), func(t *testing.T) {
			a, b := gemmAMXTestInputs(32, k, 32, k)
			ap, bp := packGemmAMXTestTile(a, b, k)
			apBefore, bpBefore := slices.Clone(ap), slices.Clone(bp)

			pairPadded := runGemmAMXTestTile(t, gemmF32TileAMX32x32Pair, ap, bp, k, ldc, poison)
			pair := contiguousGemmAMXTile(pairPadded, ldc)
			checkTolerance(t, pair, gemmF32Ref(a, b, 32, k, 32), k)
			checkGemmAMXPadding(t, pairPadded, ldc, poison)
			if !equalGemmAMXFloat32Bits(ap, apBefore) || !equalGemmAMXFloat32Bits(bp, bpBefore) {
				t.Fatal("pair tile mutated a packed input")
			}

			if generation == amxGenerationM2 || generation == amxGenerationM3 {
				quadPadded := runGemmAMXTestTile(t, gemmF32TileAMX32x32, ap, bp, k, ldc, poison)
				quad := contiguousGemmAMXTile(quadPadded, ldc)
				checkTolerance(t, quad, gemmF32Ref(a, b, 32, k, 32), k)
				checkGemmAMXPadding(t, quadPadded, ldc, poison)
				checkGemmAMXBitIdentity(t, pair, quad)
				if !equalGemmAMXFloat32Bits(ap, apBefore) || !equalGemmAMXFloat32Bits(bp, bpBefore) {
					t.Fatal("quad tile mutated a packed input")
				}
			}
		})
	}
}

func TestGemmAMXSelectedGenerationRoute(t *testing.T) {
	requireAppleAMX(t)
	ks := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129}
	for idx, k := range ks {
		m, n := 32, 32
		switch idx % 3 {
		case 1:
			m, n = 33, 47
		case 2:
			m, n = 61, 70
		}
		t.Run(fmt.Sprintf("m_%d_k_%d_n_%d", m, k, n), func(t *testing.T) {
			a, bm := gemmAMXTestInputs(m, k, n, idx)
			aBefore, bBefore := slices.Clone(a), slices.Clone(bm)
			c := make([]float32, m*n)
			for i := range c {
				c[i] = 7.25 // the operation has store, not accumulate, semantics
			}
			if !gemmF32AMX(a, bm, c, m, k, n) {
				t.Fatal("selected AMX generation route unexpectedly punted")
			}
			checkTolerance(t, c, gemmF32Ref(a, bm, m, k, n), k)
			if !equalGemmAMXFloat32Bits(a, aBefore) || !equalGemmAMXFloat32Bits(bm, bBefore) {
				t.Fatal("selected AMX route mutated an input")
			}

			// Reuse the same nonzero destination with different operands. This
			// catches stale packed panels and incomplete destination stores.
			a2, b2 := gemmAMXTestInputs(m, k, n, idx+101)
			a2Before, b2Before := slices.Clone(a2), slices.Clone(b2)
			if !gemmF32AMX(a2, b2, c, m, k, n) {
				t.Fatal("second selected AMX generation route unexpectedly punted")
			}
			checkTolerance(t, c, gemmF32Ref(a2, b2, m, k, n), k)
			if !equalGemmAMXFloat32Bits(a2, a2Before) || !equalGemmAMXFloat32Bits(b2, b2Before) {
				t.Fatal("second selected AMX route mutated an input")
			}
		})
	}
}

func checkGemmAMXClass(t *testing.T, got []float32, m, n, ldc int, class string) {
	t.Helper()
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			v := float64(got[i*ldc+j])
			ok := false
			switch class {
			case "nan":
				ok = math.IsNaN(v)
			case "+inf":
				ok = math.IsInf(v, 1)
			case "-inf":
				ok = math.IsInf(v, -1)
			}
			if !ok {
				t.Fatalf("output [%d,%d] = %v, want class %s", i, j, got[i*ldc+j], class)
			}
		}
	}
}

func TestGemmAMXSpecialValueClasses(t *testing.T) {
	generation := requireAppleAMX(t)
	for _, class := range []string{"nan", "+inf", "-inf"} {
		for _, k := range []int{3, 4, 5, 8, 9} {
			t.Run(fmt.Sprintf("%s_k_%d", class, k), func(t *testing.T) {
				a := make([]float32, 32*k)
				bm := make([]float32, k*32)
				for i := range a {
					a[i] = 0.5
				}
				for i := range bm {
					bm[i] = 0.25
				}
				for r := 0; r < 32; r++ {
					switch class {
					case "nan":
						a[r*k] = float32(math.NaN())
					case "+inf":
						a[r*k] = float32(math.Inf(1))
					case "-inf":
						a[r*k] = float32(math.Inf(-1))
					}
				}
				ap, bp := packGemmAMXTestTile(a, bm, k)
				apBefore, bpBefore := slices.Clone(ap), slices.Clone(bp)
				const ldc = 35
				pair := runGemmAMXTestTile(t, gemmF32TileAMX32x32Pair, ap, bp, k, ldc, 4)
				checkGemmAMXClass(t, pair, 32, 32, ldc, class)
				checkGemmAMXPadding(t, pair, ldc, 4)
				if !equalGemmAMXFloat32Bits(ap, apBefore) || !equalGemmAMXFloat32Bits(bp, bpBefore) {
					t.Fatal("pair special-value tile mutated a packed input")
				}
				if generation == amxGenerationM2 || generation == amxGenerationM3 {
					quad := runGemmAMXTestTile(t, gemmF32TileAMX32x32, ap, bp, k, ldc, 4)
					checkGemmAMXClass(t, quad, 32, 32, ldc, class)
					checkGemmAMXPadding(t, quad, ldc, 4)
					if !equalGemmAMXFloat32Bits(ap, apBefore) || !equalGemmAMXFloat32Bits(bp, bpBefore) {
						t.Fatal("quad special-value tile mutated a packed input")
					}
				}

				// The registered full operation must carry the same class through
				// its selected generation route and ragged NEON tails.
				const m, n = 33, 47
				fullA := make([]float32, m*k)
				fullB := make([]float32, k*n)
				for i := range fullA {
					fullA[i] = 0.5
				}
				for i := range fullB {
					fullB[i] = 0.25
				}
				for r := 0; r < m; r++ {
					switch class {
					case "nan":
						fullA[r*k] = float32(math.NaN())
					case "+inf":
						fullA[r*k] = float32(math.Inf(1))
					case "-inf":
						fullA[r*k] = float32(math.Inf(-1))
					}
				}
				fullABefore, fullBBefore := slices.Clone(fullA), slices.Clone(fullB)
				fullC := make([]float32, m*n)
				for i := range fullC {
					fullC[i] = 4
				}
				if !gemmF32AMX(fullA, fullB, fullC, m, k, n) {
					t.Fatal("registered special-value route unexpectedly punted")
				}
				checkGemmAMXClass(t, fullC, m, n, n, class)
				if !equalGemmAMXFloat32Bits(fullA, fullABefore) || !equalGemmAMXFloat32Bits(fullB, fullBBefore) {
					t.Fatal("registered special-value route mutated an input")
				}
			})
		}
	}

	t.Run("signed_zero", func(t *testing.T) {
		const ldc = 35
		a := make([]float32, 32)
		bm := make([]float32, 32)
		for r := range a {
			a[r] = float32(math.Copysign(0, -1))
		}
		for j := range bm {
			bm[j] = 1
		}
		ap, bp := packGemmAMXTestTile(a, bm, 1)
		pair := contiguousGemmAMXTile(runGemmAMXTestTile(t, gemmF32TileAMX32x32Pair, ap, bp, 1, ldc, 4), ldc)
		for i, v := range pair {
			if v != 0 || math.Signbit(float64(v)) {
				t.Fatalf("pair output %d = %v (bits %#x), want +0", i, v, math.Float32bits(v))
			}
		}
		if generation == amxGenerationM2 || generation == amxGenerationM3 {
			quad := contiguousGemmAMXTile(runGemmAMXTestTile(t, gemmF32TileAMX32x32, ap, bp, 1, ldc, 4), ldc)
			checkGemmAMXBitIdentity(t, pair, quad)
		}
	})
}
