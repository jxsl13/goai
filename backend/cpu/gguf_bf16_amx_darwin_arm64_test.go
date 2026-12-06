//go:build goexperiment.simd && !bf16resident

package cpu

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func TestResidentBF16AMXMatchesNEON(t *testing.T) {
	if !residentBF16AMXPhysical || gemmF32AMX == nil {
		t.Skip("AMX quad loads unavailable")
	}
	random := rand.New(rand.NewPCG(1, 2))
	for _, m := range []int{32, 33, 36, 63, 64, 124, 128, 255, 256, 257, 288, 289, 384, 512, 513} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			const n, k = 160, 132
			w := residentBF16Weight{k: k, n: n, packed: make([]uint16, k*n)}
			for i := range w.packed {
				w.packed[i] = uint16(math.Float32bits(random.Float32()*2-1) >> 16)
			}
			input := make([]float32, m*k)
			for i := range input {
				input[i] = random.Float32()*2 - 1
			}
			got, want := make([]float32, m*n), make([]float32, m*n)
			if !w.matmulWide(input, got, m) {
				t.Fatal("AMX declined the supported shape")
			}
			const columns = checkpointBF16Columns
			panel := make([]float32, k*columns)
			for col := 0; col < n; col += columns {
				widenCheckpointBF16Panel(&panel[0], &w.packed[col*k], k)
				row := 0
				for ; row+4 <= m; row += 4 {
					checkpointWidenedTile4x16(&input[row*k], &panel[0], &want[row*n+col], k, k, n)
				}
				for ; row < m; row++ {
					checkpointBF16Tile2x16(&input[row*k], &w.packed[col*k], &want[row*n+col], k, k, n, 1)
				}
			}
			for i, value := range got {
				if math.Float32bits(value) != math.Float32bits(want[i]) {
					t.Fatalf("output %d: AMX %08x, NEON %08x", i, math.Float32bits(value), math.Float32bits(want[i]))
				}
			}
		})
	}
}
