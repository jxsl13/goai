//go:build darwin && cgo && arm64 && goexperiment.simd

package cpu

// Apple Accelerate cblas_sgemm fast path (ADR-0027, Path A). On Apple silicon
// Accelerate's BLAS runs on the AMX matrix coprocessor (~512 f32 FLOPs/cycle
// per block; the same door torch-cpu/numpy use), which pure NEON cannot
// reach: ~2650 GFLOP/s @1024³ vs ~795 for the ADR-0026 NEON kernel and 2584
// for torch-cpu. The binding itself lives in internal/accel (a cgo package
// cannot also carry the Plan9 kernels); this file just installs the hook.
// With CGO_ENABLED=0 both files drop out, gemmF32Accel stays nil, and the
// pure-Go NEON/raw-AMX paths serve everything — fully functional.
//
// Numerics: Accelerate accumulates f32-native (vendor SGEMM convention), the
// same contract as the NEON kernel → covered by the ADR-0021 tolerance policy
// and the gemmF32Tolerant parity tests (rtol 2e-3). The default (non-simd)
// build never sees this file and stays bit-exact. F64 is untouched.
//
// Accelerate self-threads across the AMX blocks, so it is called ONCE for the
// whole matrix — never from inside parallelWork.

import (
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"sync/atomic"
	"syscall"

	"github.com/jxsl13/goai/backend/cpu/internal/accel"
	"github.com/jxsl13/goai/internal/hostmatmul"
	nativeParallel "github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var isM2Pro = func() bool {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	return err == nil && brand == "Apple M2 Pro"
}()

var m2ProjectionWorkers = func() int {
	if !isM2Pro {
		return 0
	}
	if !accel.HasThreadMode() {
		return 1
	}
	workers := nativeParallel.Workers()
	if limit, err := strconv.Atoi(os.Getenv("VECLIB_MAXIMUM_THREADS")); err == nil && limit > 0 {
		workers = min(workers, limit)
	}
	return workers
}()

var physicalM2Pro = func() bool {
	if !isM2Pro {
		return false
	}
	guest, err := syscall.SysctlUint32("kern.hv_vmm_present")
	return err == nil && guest == 0
}()

var m2CheckpointAMXPhysical = physicalM2Pro && m2ProjectionWorkers >= 8

func init() {
	if accel.SGEMM != nil {
		gemmF32Accel = func(a, b, c []float32, m, k, n int) bool {
			accel.SGEMM(a, b, c, m, k, n)
			return true
		}
	}
	gemmF32GemvAccel = accel.SGEMV
	if m2ProjectionWorkers > 0 {
		convGradDGEMM = accel.DGEMM
	}
}

// matmulViewsF32 passes transpose flags, physical leading dimensions and
// slice offsets to Accelerate. Dense products retain their normal dispatch.
func matmulViewsF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m == 0 || k == 0 || n == 0 || max(m, k, n) > math.MaxInt32 {
		return false
	}
	if a.IsContiguous() && a.Offset() == 0 && b.IsContiguous() && b.Offset() == 0 {
		return false
	}
	lda, ta, ok := hostmatmul.BLASLayout(a)
	if !ok {
		return false
	}
	ldb, tb, ok := hostmatmul.BLASLayout(b)
	if !ok {
		return false
	}
	x := a.Storage().F32()[a.Offset():]
	weights := b.Storage().F32()[b.Offset():]
	dst := out.Storage().F32()
	// Medium batches amortize a partial AMX tile at twenty-four rows or
	// when their feature width is large enough.
	if m2CheckpointAMXPhysical && gemmF32AMX != nil && !ta && tb &&
		m >= 24 && m <= 128 && m%8 == 0 && (m == 24 || m%32 == 0 || k >= 4096) &&
		k >= 2048 && k <= 8192 && k%4 == 0 && n%32 == 0 &&
		m2NEONCheckpointWorkers(m, true) &&
		(n >= 4096 || m == 32 && n >= 2048 && k <= n && runtime.GOMAXPROCS(0) == 8) {
		matmulAMXCheckpoint(x, weights, dst, m, k, n, lda, ldb)
		if m2CheckpointResultsFinite(dst[:m*n]) {
			return true
		}
	}
	// Short checkpoint projections with large weights can reuse NEON
	// weight tiles across the activation rows.
	if (m >= 1 && m <= 8 || m == 16) && !ta && tb &&
		int64(k)*int64(n) >= 2<<20 &&
		matmulM2NEONCheckpoint(a, b, out, m, k, n, lda, ldb) {
		return true
	}
	if m2ProjectionWorkers > 0 && !ta && tb && m <= 4 && k >= 256 && n >= 256 {
		workers := min(runtime.GOMAXPROCS(0), m2ProjectionWorkers)
		if splitM2Checkpoint(m, k, n, workers) {
			return gemvM2Checkpoint(x, weights, dst, m, k, n, lda, ldb, workers)
		}
		if m == 2 {
			return accel.SGEMVCheckpoint(x, weights, dst, m, k, n, lda, ldb, n, false)
		}
	}
	// The vendor's strided kernel can pick a different NaN payload. Let
	// the materialized path reproduce its original exceptional result.
	return accel.SGEMMViews(x, weights, dst, m, k, n, lda, ldb, ta, tb)
}

func matmulM2NEONCheckpoint(a, b, out *tensor.Tensor, m, k, n, lda, ldb int) bool {
	packedRows := m == 4 || m == 8
	fullTile := packedRows || m == 16
	fused := k >= 2048 && k <= 8192 && k%4 == 0 &&
		n%checkpointPanelColumns == 0 && int64(k)*int64(n) >= 4<<20
	if (!packedRows && !fused) || !m2NEONCheckpointWorkers(m, fused) {
		return false
	}
	dst := out.Storage().F32()[:m*n]
	if fused && m <= 2 {
		x := a.Storage().F32()[a.Offset():]
		weights := b.Storage().F32()[b.Offset():]
		const width = 16
		parallelWork(n/width, m*k*width, func(lo, hi int) {
			for j := lo * width; j < hi*width; j += width {
				gemmFused2x16Checkpoint(&x[0], &weights[j*ldb], &dst[j], k, lda, ldb, n, m)
			}
		})
	} else if fused && !fullTile {
		matmulM2PaddedCheckpoint(a, b, dst, m, k, n, lda, ldb)
	} else if fused {
		tile := gemmFused4x8Checkpoint
		if m >= 8 {
			tile = gemmFused8x8Checkpoint
		}
		x := a.Storage().F32()[a.Offset():]
		weights := b.Storage().F32()[b.Offset():]
		parallelWork(n/checkpointPanelColumns, m*k*checkpointPanelColumns, func(lo, hi int) {
			for j := lo * checkpointPanelColumns; j < hi*checkpointPanelColumns; j += 8 {
				tile(&x[0], &weights[j*ldb], &dst[j], k, lda, ldb, n)
				if m == 16 {
					tile(&x[8*lda], &weights[j*ldb], &dst[8*n+j], k, lda, ldb, n)
				}
			}
		})
	} else if !matmulBatchedTransposedNeonF32(a, b, out, m, k, n) {
		return false
	}
	return m2CheckpointResultsFinite(dst)
}

// Reject exceptional values so the materialized kernel can reproduce them.
func m2CheckpointResultsFinite(dst []float32) bool {
	return !slices.ContainsFunc(dst, func(v float32) bool {
		return math.Float32bits(v)&0x7f800000 == 0x7f800000
	})
}

// gemmFused4x8Checkpoint reads rows of checkpoint weights, transposes four
// features at a time in NEON registers and accumulates in ascending feature
// order. k is positive and divisible by four.
//
//go:noescape
func gemmFused4x8Checkpoint(x, weights, dst *float32, k, lda, ldb, ldc int)

// gemmFused8x8Checkpoint applies the same feature reduction to eight rows.
//
//go:noescape
func gemmFused8x8Checkpoint(x, weights, dst *float32, k, lda, ldb, ldc int)

func m2NEONCheckpointWorkers(rows int, fused bool) bool {
	// Keep the Accelerate path for smaller native or Go worker budgets.
	if m2ProjectionWorkers < 8 {
		return false
	}
	workers := runtime.GOMAXPROCS(0)
	// Eight-row prompts using packed panels lost throughput at twelve Go workers.
	return workers == 8 || (rows == 4 || fused) && workers > 8 && workers <= 12
}

// One or two rows benefit from splitting wide bandwidth-bound products.
// For three or four rows, several GEMVs can reuse smaller weight matrices.
func splitM2Checkpoint(m, k, n, workers int) bool {
	if workers < 4 || n < 8192 {
		return false
	}
	weights := int64(k) * int64(n)
	if m <= 2 && weights >= 16<<20 {
		return true
	}
	return workers >= 8 && weights >= 2<<20 && (m <= 2 || weights <= 8<<20)
}

func gemvM2Checkpoint(x, weights, dst []float32, m, k, n, lda, ldb, workers int) bool {
	const width = 64
	blocks := (n + width - 1) / width
	workers = min(workers, blocks)
	var bad atomic.Bool
	nativeParallel.Rows(workers, func(lo, hi int) {
		start, end := lo*blocks/workers*width, min(hi*blocks/workers*width, n)
		if !accel.SGEMVCheckpoint(x, weights[start*ldb:], dst[start:], m, k, end-start, lda, ldb, n, true) {
			bad.Store(true)
		}
	})
	return !bad.Load()
}

// ParallelMatMul reports whether this host is tuned to schedule short
// checkpoint projections concurrently.
func (*Backend) ParallelMatMul(rows int) bool {
	workers := min(m2ProjectionWorkers, runtime.GOMAXPROCS(0))
	// Single-row measurements favored the four-thread native budget.
	return workers >= 4 && (rows > 1 || workers == 4)
}

// matmulM2PaddedCheckpoint pads only the activation and copies only the
// valid output rows from each tile.
func matmulM2PaddedCheckpoint(a, b *tensor.Tensor, dst []float32, m, k, n, lda, ldb int) {
	rows := 4
	tile := gemmFused4x8Checkpoint
	if m > 4 {
		rows = 8
		tile = gemmFused8x8Checkpoint
	}
	x := a.Storage().F32()[a.Offset():]
	weights := b.Storage().F32()[b.Offset():]
	padded := getF32Raw(rows * k)
	defer putF32(padded)
	for i := range m {
		copy((*padded)[i*k:][:k], x[i*lda:][:k])
	}
	clear((*padded)[m*k:])
	parallelWork(n/checkpointPanelColumns, m*k*checkpointPanelColumns, func(lo, hi int) {
		var scratch [8 * 8]float32
		for j := lo * checkpointPanelColumns; j < hi*checkpointPanelColumns; j += 8 {
			tile(&(*padded)[0], &weights[j*ldb], &scratch[0], k, k, ldb, 8)
			for i := range m {
				copy(dst[i*n+j:][:8], scratch[i*8:][:8])
			}
		}
	})
}

// gemmFused2x16Checkpoint stores one or two rows without padded output.
// The feature reduction uses the same ascending order as the other tiles.
//
//go:noescape
func gemmFused2x16Checkpoint(x, weights, dst *float32, k, lda, ldb, ldc, rows int)
