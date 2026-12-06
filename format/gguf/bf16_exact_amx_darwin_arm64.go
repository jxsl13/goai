package gguf

import (
	"sync"
	"syscall"
	"unsafe"
)

// Enable the quad-load kernel on physical M2 systems where macOS
// preserves AMX registers across operating-system preemption.
var bf16ExactAMXAvailable = func() bool {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	if err != nil {
		return false
	}
	switch brand {
	case "Apple M2", "Apple M2 Pro", "Apple M2 Max", "Apple M2 Ultra":
		guest, err := syscall.SysctlUint32("kern.hv_vmm_present")
		return err == nil && guest == 0
	}
	return false
}()

//go:noescape
func packBF16AMXFourColumns(packed *float64, weights *byte, k int)

//go:noescape
func bf16AMXTile16x32(activation, weights, output *float64, k int)

type amxBF16Scratch struct {
	weights []float64
	results [16*32 + 7]float64
}

var amxBF16Pool = sync.Pool{New: func() any { return new(amxBF16Scratch) }}

const amxBF16ActivationPoolLimit = 1 << 19

var amxBF16ActivationPool = sync.Pool{New: func() any { return new([]float64) }}

func borrowAMXBF16Activation(n int) ([]float64, *[]float64) {
	if n > amxBF16ActivationPoolLimit {
		return make([]float64, n), nil
	}
	holder := amxBF16ActivationPool.Get().(*[]float64)
	if cap(*holder) < n {
		*holder = make([]float64, n)
	}
	return (*holder)[:n], holder
}

func alignBF16AMXF64(values []float64, align int) []float64 {
	address := uintptr(unsafe.Pointer(&values[0]))
	offset := int(-address&uintptr(align-1)) / 8
	return values[offset:]
}

func bf16DecodeExactAMX(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const rowTile, columnTile = 16, 32
	if !bf16ExactAMXAvailable || m < 16 || m > 128 || n < 128 ||
		k < 128 || k%4 != 0 || k > 8192 {
		return false
	}
	// Small partial tiles can spend more time packing than computing.
	if m < 32 && int64(m)*int64(n)*int64(k) < 1<<20 {
		return false
	}
	// Pack each input row once. Workers independently pack the current
	// weight panel and reuse it across every activation tile.
	padded := ((m + rowTile - 1) / rowTile) * rowTile
	activation, holder := borrowAMXBF16Activation(padded*k + 15)
	if holder != nil {
		defer amxBF16ActivationPool.Put(holder)
	}
	a := alignBF16AMXF64(activation, 128)
	if padded != m {
		for feature := range k {
			start := (padded-rowTile)*k + feature*rowTile
			clear(a[start+m%rowTile : start+rowTile])
		}
	}
	for row := range m {
		panel, lane := row/rowTile, row%rowTile
		dst := a[panel*k*rowTile+lane:]
		for feature, value := range input[row*k:][:k] {
			dst[feature*rowTile] = float64(value)
		}
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columnTile, func(lo, hi int) {
		work := amxBF16Pool.Get().(*amxBF16Scratch)
		defer amxBF16Pool.Put(work)
		need := k*columnTile + 31
		if cap(work.weights) < need {
			work.weights = make([]float64, need)
		}
		b := alignBF16AMXF64(work.weights[:need], 256)
		tile := alignBF16AMXF64(work.results[:], 64)
		column := lo
		for ; column+columnTile <= hi; column += columnTile {
			for c := 0; c < columnTile; c += 4 {
				packBF16AMXFourColumns(&b[c], &weights[(column+c)*rowBytes], k)
			}
			for row := 0; row < m; row += rowTile {
				bf16AMXTile16x32(&a[row*k], &b[0], &tile[0], k)
				for r := 0; r < min(rowTile, m-row); r++ {
					dst := output[(row+r)*n+column:][:columnTile]
					for c, value := range tile[r*columnTile:][:columnTile] {
						if value != value {
							raw := weights[(column+c)*rowBytes:][:rowBytes]
							value = dotBF16Row(input[(row+r)*k:][:k], raw)
						}
						dst[c] = float32(value)
					}
				}
			}
		}
		for ; column < hi; column++ {
			weightRow := weights[column*rowBytes:][:rowBytes]
			for row := range m {
				output[row*n+column] = float32(dotBF16Row(input[row*k:][:k], weightRow))
			}
		}
	})
	return true
}
