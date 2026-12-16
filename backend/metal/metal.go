//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -fobjc-arc -x objective-c
#cgo LDFLAGS: -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -framework Foundation
#include <stdlib.h>
#include "metal_bridge.h"
*/
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/tensor"
)

var concurrentDecodeRecorder atomic.Bool

// device is the metal tensor.Device. Tensor memory stays host-side (Apple
// Silicon UMA); the kernel copies through shared MTLBuffers per call — honest
// about the current transfer cost; zero-copy is a later optimization.
type device struct{}

// cpuPrefers reports the optimized CPU backend when it registers its OWN kernel for
// op — the ADR-0008 routing gate (§T534/§T535): per-op memory-bound elementwise on
// host-resident tensors is faster on a single SIMD CPU pass than a GPU round-trip,
// but ONLY where the cpu backend actually has the kernel (otherwise the dispatch
// would fall through to the slow reference and LOSE).
func cpuPrefers(op backend.Op, dt tensor.Dtype) (backend.Backend, bool) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		return nil, false
	}
	if _, has := cpu.Kernel(op, dt); !has {
		return nil, false
	}
	return cpu, true
}

func (device) Kind() tensor.DeviceKind     { return tensor.KindMetal }
func (d device) String() string            { return d.Kind().String() }
func (device) Allocator() tensor.Allocator { return tensor.Heap() }

// Backend implements backend.Backend over Metal/MPS. Synchronous: every kernel
// commits and waits before returning, so Synchronize is a no-op (§V14 permits
// async later without an API break).
type Backend struct{}

func (Backend) Name() backend.Name    { return backend.Metal }
func (Backend) Device() tensor.Device { return device{} }
func (Backend) Synchronize() error    { return nil }

// Available reports whether a Metal device with MPS support exists.
func Available() bool { return C.mtl_available() == 1 }

// DeviceName returns the name of the Metal device used by this backend,
// or an empty string when Metal is unavailable.
func DeviceName() string {
	name := C.mtl_copy_device_name()
	if name == nil {
		return ""
	}
	defer C.free(unsafe.Pointer(name))
	return C.GoString(name)
}

// RecorderProfilingAvailable reports whether the Metal device supports timestamp counter
// sampling at encoder stage boundaries. Check it before NewProfilingRecorder when profiling is
// optional; Metal can be available on devices that do not expose this counter-sampling mode.
func RecorderProfilingAvailable() bool { return C.mtl_recorder_profile_support() == 0 }

// MemoryBudget reports the active device's recommended working-set size, current
// allocation in bytes, and registry identifier. The boolean reports whether the
// device provides a working-set limit.
func MemoryBudget() (limit, allocated int64, registryID uint64, ok bool) {
	var maxBytes, current, registry C.uint64_t
	ok = C.mtl_memory_budget(&maxBytes, &current, &registry) != 0
	return int64(min(uint64(maxBytes), math.MaxInt64)), int64(min(uint64(current), math.MaxInt64)),
		uint64(registry), ok
}

// AvailableMemory implements backend.MemoryProber using Metal's remaining
// recommended working-set budget, which is safer for placement than total UMA.
func (Backend) AvailableMemory() (bytes int64, ok bool) {
	limit, allocated, _, ok := MemoryBudget()
	return max(0, limit-allocated), ok
}

// ggml quant type codes accelerated by the in-kernel quantized matmuls (§R94/§R100/§R99).
const (
	qtF32     = 0
	qtF16     = 1
	qtQ4_0    = 2
	qtQ4_1    = 3
	qtQ5_0    = 6
	qtQ5_1    = 7
	qtQ8_0    = 8
	qtQ2_K    = 10
	qtQ3_K    = 11
	qtQ5_K    = 13
	qtQ4_K    = 12
	qtQ6_K    = 14
	qtIQ2_XXS = 16
	qtIQ2_XS  = 17
	qtIQ3_XXS = 18
	qtIQ1_S   = 19
	qtIQ4_NL  = 20
	qtIQ3_S   = 21
	qtIQ2_S   = 22
	qtIQ4_XS  = 23
	qtIQ1_M   = 29
	qtBF16    = 30
	qtTQ1_0   = 34
	qtTQ2_0   = 35
	qtMXFP4   = 39
	qtNVFP4   = 40
	qtQ1_0    = 41
)

// UploadQuant implements backend.ResidentQuantMatMuler (§T154): it uploads a supported quantized
// weight to a persistent Metal buffer and returns a handle that reuses it across inference steps.
// It returns backend.ErrQuantUnsupported when the generic host-bound route is not accelerated so
// the caller falls back to its faster CPU path.
func (Backend) UploadQuant(weight []byte, quantType uint32, n, k int) (backend.ResidentWeight, error) {
	// The fused Q4_1, IQ1, IQ2, IQ3, IQ4_NL, and IQ4_XS ARM64 host kernels beat standalone Metal submissions
	// for the latency-sensitive small/medium shapes on M2.
	// Keep generic QuantLinear on those CPU routes; nlp/gpu opts into explicit compressed
	// device residency, where a whole decode step amortizes submission overhead.
	if quantType == qtF32 || quantType == qtF16 || quantType == qtQ4_1 || quantType == qtIQ2_XXS || quantType == qtIQ2_XS || quantType == qtIQ3_XXS || quantType == qtIQ1_S || quantType == qtIQ4_NL || quantType == qtIQ3_S || quantType == qtIQ2_S || quantType == qtIQ4_XS || quantType == qtIQ1_M || quantType == qtBF16 || quantType == qtTQ1_0 || quantType == qtTQ2_0 || quantType == qtMXFP4 || quantType == qtQ1_0 {
		return nil, backend.ErrQuantUnsupported
	}
	rw, err := uploadResident(weight, quantType, n, k)
	if err != nil {
		return nil, err // ErrQuantUnsupported for a type without a resident kernel; also avoids
		// wrapping a nil *ResidentQWeight in a non-nil interface.
	}
	return rw, nil
}

// QMatMul implements backend.QuantMatMuler (§T142): it dispatches a quantized linear layer to
// the matching generic host-bound in-kernel Metal matmul, returning backend.ErrQuantUnsupported
// when the type lacks a kernel or its measured CPU route is faster.
func (Backend) QMatMul(x *tensor.Tensor, weight []byte, quantType uint32, n, k int) (*tensor.Tensor, error) {
	switch quantType {
	case qtQ4_0:
		return QMatMulQ4_0(x, weight, n, k)
	case qtQ8_0:
		return QMatMulQ8_0(x, weight, n, k)
	case qtQ2_K:
		return QMatMulQ2_K(x, weight, n, k)
	case qtQ3_K:
		return QMatMulQ3_K(x, weight, n, k)
	case qtQ4_K:
		return QMatMulQ4_K(x, weight, n, k)
	case qtQ5_K:
		return QMatMulQ5_K(x, weight, n, k)
	case qtQ6_K:
		return QMatMulQ6_K(x, weight, n, k)
	case qtNVFP4:
		return qMatMulCompact(x, weight, n, k, 64, 36, qtNVFP4, "NVFP4")
	default:
		return nil, backend.ErrQuantUnsupported
	}
}

// QMatMulQ8_0 computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q8_0-quantized [N,K] matrix (row-major, K/32 blocks of [f16 scale + 32 int8], §R94)
// dequantized in-kernel — a quantized linear layer run on Metal without materializing the
// full-precision weights, the building block of GPU quantized inference (§T136). K must be a
// multiple of 32 and weight must be N·(K/32)·34 bytes. Accumulation is f32 (the reference
// gguf.QMatMul is f64), so results match it within a crossTol, not bit-exactly (§V11).
func QMatMulQ8_0(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ8_0 x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ8_0 is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%32 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ8_0 K=%d must be a positive multiple of 32", k)
	}
	nb := k / 32
	if len(weight) != n*nb*34 {
		return nil, fmt.Errorf("metal: QMatMulQ8_0 weight %d bytes != %d (N·K/32·34)", len(weight), n*nb*34)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q8_0(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ8_0 failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ4_0 computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q4_0-quantized [N,K] matrix (row-major, K/32 blocks of [f16 scale + 16 bytes of 32 4-bit
// nibbles], 18 B/block, §R94): low nibble → element i, high nibble → element i+16, value =
// d·(nibble−8). Dequantized in-kernel so the full-precision weights are never materialized — the
// GPU path for the very common Q4_0 GGUF format (§T166). K must be a multiple of 32 and weight
// must be N·(K/32)·18 bytes. f32 accumulation (the reference gguf.QMatMul is f64), so results
// match within a crossTol, not bit-exactly (§V11).
func QMatMulQ4_0(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ4_0 x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ4_0 is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%32 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_0 K=%d must be a positive multiple of 32", k)
	}
	nb := k / 32
	if len(weight) != n*nb*18 {
		return nil, fmt.Errorf("metal: QMatMulQ4_0 weight %d bytes != %d (N·K/32·18)", len(weight), n*nb*18)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q4_0(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_0 failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ4_1 computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is an
// affine Q4_1 [N,K] matrix. Each 20-byte block stores f16 d, f16 m, then 16 split-half nibble
// bytes; values reconstruct as d*q+m for q in [0,15]. The compressed matrix is decoded in-kernel
// and accumulation is f32, so results match the f64 gguf.QMatMul reference within crossTol.
func QMatMulQ4_1(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ4_1 x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ4_1 is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%32 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_1 K=%d must be a positive multiple of 32", k)
	}
	nb := k / 32
	if len(weight) != n*nb*20 {
		return nil, fmt.Errorf("metal: QMatMulQ4_1 weight %d bytes != %d (N·K/32·20)", len(weight), n*nb*20)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q4_1(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_1 failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ4_NL computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is
// an IQ4_NL [N,K] matrix. Each 18-byte block stores f16 d followed by 16 split-half nibble
// bytes; the nibbles index ggml's fixed nonlinear 16-value codebook. The compressed matrix is
// decoded in-kernel and accumulation is f32, so results match the f64 gguf.QMatMul reference
// within crossTol.
func QMatMulIQ4_NL(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ4_NL x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_NL is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%32 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_NL K=%d must be a positive multiple of 32", k)
	}
	nb := k / 32
	if len(weight) != n*nb*18 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_NL weight %d bytes != %d (N·K/32·18)", len(weight), n*nb*18)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq4_nl(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_NL failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ4_XS computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU from exact
// GGUF type-23 super-blocks. Each 136-byte block stores f16 d, eight packed signed
// six-bit sub-scales, and eight 32-value split-nibble IQ4_NL codebook groups.
func QMatMulIQ4_XS(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ4_XS x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_XS is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_XS K=%d must be a positive multiple of 256", k)
	}
	nb := k / 256
	if len(weight) != n*nb*136 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_XS weight %d bytes != %d (N·K/256·136)", len(weight), n*nb*136)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq4_xs(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ4_XS failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ2_XXS computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-16 blocks. Each 66-byte block stores f16 d and eight pairs of four
// eight-value grid indices plus four seven-bit sign indices and one scale.
func QMatMulIQ2_XXS(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XXS x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XXS is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XXS K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*66 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XXS weight %d bytes != %d (N·K/256·66)", len(weight), n*blocks*66)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ2Grid(qtIQ2_XXS); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq2_xxs(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XXS failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ2_XS computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-17 blocks. Each 74-byte block stores f16 d, thirty-two packed 9-bit grid
// and 7-bit sign words, plus sixteen explicit four-bit scales.
func QMatMulIQ2_XS(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XS x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XS is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XS K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*74 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XS weight %d bytes != %d (N·K/256·74)", len(weight), n*blocks*74)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ2Grid(qtIQ2_XS); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq2_xs(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_XS failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ2_S computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-22 blocks. Each 82-byte block stores f16 d, thirty-two low grid
// indices, thirty-two direct sign bytes, eight high-index bytes, and eight
// packed scale bytes.
func QMatMulIQ2_S(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ2_S x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_S is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_S K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*82 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_S weight %d bytes != %d (N·K/256·82)", len(weight), n*blocks*82)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ2Grid(qtIQ2_S); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq2_s(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ2_S failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulTQ1_0 computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-34 blocks. Each 54-byte block stores forty-eight base-243 five-trit
// groups, four four-trit tails, and one trailing f16 scale.
func QMatMulTQ1_0(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	return qMatMulTQ(x, weight, n, k, qtTQ1_0, 54, "TQ1_0")
}

// QMatMulTQ2_0 computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-35 blocks. Each 66-byte block stores 256 two-bit codes followed by one
// trailing f16 scale; raw code three intentionally reconstructs as +2.
func QMatMulTQ2_0(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	return qMatMulTQ(x, weight, n, k, qtTQ2_0, 66, "TQ2_0")
}

func qMatMulTQ(x *tensor.Tensor, weight []byte, n, k int, qt, blockBytes int, name string) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMul%s x must be [M,%d], got %v", name, k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMul%s is f32-only, got %v", name, x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMul%s K=%d must be a positive multiple of 256", name, k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*blockBytes {
		return nil, fmt.Errorf("metal: QMatMul%s weight %d bytes != %d (N·K/256·%d)", name, len(weight), n*blocks*blockBytes, blockBytes)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	var rc C.int
	if qt == qtTQ1_0 {
		rc = C.mtl_qmatmul_tq1_0(
			(*C.float)(&xc.Storage().F32()[0]),
			(*C.uchar)(unsafe.Pointer(&weight[0])),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(m), C.int(k), C.int(n),
		)
	} else {
		rc = C.mtl_qmatmul_tq2_0(
			(*C.float)(&xc.Storage().F32()[0]),
			(*C.uchar)(unsafe.Pointer(&weight[0])),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(m), C.int(k), C.int(n),
		)
	}
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMul%s failed (code %d)", name, int(rc))
	}
	return out, nil
}

// QMatMulQ1_0 computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-41 blocks. Each 18-byte block stores one leading f16 scale and sixteen
// LSB-first sign bytes for 128 binary weights.
func QMatMulQ1_0(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	return qMatMulCompact(x, weight, n, k, 128, 18, qtQ1_0, "Q1_0")
}

// QMatMulMXFP4 computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-39 blocks. Each 17-byte block stores one leading E8M0 scale and sixteen
// split-half E2M1 nibble bytes for 32 weights.
func QMatMulMXFP4(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	return qMatMulCompact(x, weight, n, k, 32, 17, qtMXFP4, "MXFP4")
}

func qMatMulCompact(x *tensor.Tensor, weight []byte, n, k, blockElems, blockBytes, qt int, name string) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMul%s x must be [M,%d], got %v", name, k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMul%s is f32-only, got %v", name, x.Dtype())
	}
	if k <= 0 || k%blockElems != 0 {
		return nil, fmt.Errorf("metal: QMatMul%s K=%d must be a positive multiple of %d", name, k, blockElems)
	}
	if n < 0 || n > math.MaxInt32 || k > math.MaxInt32 || x.Shape()[0] > math.MaxInt32 {
		return nil, fmt.Errorf("metal: QMatMul%s invalid shape %dx%dx%d", name, x.Shape()[0], n, k)
	}
	blocks := k / blockElems
	if len(weight) != n*blocks*blockBytes {
		return nil, fmt.Errorf("metal: QMatMul%s weight %d bytes != %d (N·K/%d·%d)", name, len(weight), n*blocks*blockBytes, blockElems, blockBytes)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	xp, wp, op := (*C.float)(&xc.Storage().F32()[xc.Offset()]), (*C.uchar)(unsafe.Pointer(&weight[0])), (*C.float)(&out.Storage().F32()[0])
	var rc C.int
	switch qt {
	case qtQ1_0:
		rc = C.mtl_qmatmul_q1_0(xp, wp, op, C.int(m), C.int(k), C.int(n))
	case qtMXFP4:
		rc = C.mtl_qmatmul_mxfp4(xp, wp, op, C.int(m), C.int(k), C.int(n))
	case qtNVFP4:
		rc = C.mtl_qmatmul_nvfp4(xp, wp, op, C.int(m), C.int(k), C.int(n))
	default:
		return nil, backend.ErrQuantUnsupported
	}
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMul%s failed (code %d)", name, int(rc))
	}
	return out, nil
}

// QMatMulIQ1_S computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-19 blocks. Each 50-byte block stores one f16 scale, thirty-two low grid
// indices, and eight packed high-index, multiplier, and delta-sign words.
func QMatMulIQ1_S(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ1_S x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_S is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_S K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*50 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_S weight %d bytes != %d (N·K/256·50)", len(weight), n*blocks*50)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ1Grid(); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq1_s(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_S failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ1_M computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-29 blocks. Each 56-byte block stores thirty-two grid indices, sixteen
// high-index/delta nibbles, and four words containing split-f16 and sub-scales.
func QMatMulIQ1_M(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ1_M x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_M is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_M K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*56 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_M weight %d bytes != %d (N·K/256·56)", len(weight), n*blocks*56)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ1Grid(); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq1_m(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ1_M failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ3_XXS computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-18 blocks. Each 98-byte block stores f16 d, 64 four-value grid indices,
// and eight packed words containing four seven-bit sign indices plus a scale.
func QMatMulIQ3_XXS(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ3_XXS x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_XXS is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_XXS K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*98 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_XXS weight %d bytes != %d (N·K/256·98)", len(weight), n*blocks*98)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ3Grid(qtIQ3_XXS); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq3_xxs(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_XXS failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulIQ3_S computes y[M,N] = x[M,K] · dequant(weight)ᵀ from exact GGUF
// type-21 blocks. Each 110-byte block stores f16 d, 64 low grid indices, eight
// high-index bytes, 32 direct-sign bytes, and four packed sub-scale bytes.
func QMatMulIQ3_S(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulIQ3_S x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_S is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_S K=%d must be a positive multiple of 256", k)
	}
	blocks := k / 256
	if len(weight) != n*blocks*110 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_S weight %d bytes != %d (N·K/256·110)", len(weight), n*blocks*110)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	if err := ensureIQ3Grid(qtIQ3_S); err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_iq3_s(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulIQ3_S failed (code %d)", int(rc))
	}
	return out, nil
}

// ResidentQWeight is a quantized weight uploaded ONCE to a device-resident GPU buffer and reused
// across many QMatMul calls (§T153/§T155) — so a decode loop, which reuses every weight for every
// token, uploads each weight a single time instead of per step. Supported k-quant, Q4_0, Q4_1,
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0,
// TQ2_0, MXFP4, Q1_0, and Q8_0 formats are represented; resident dispatch selects by quant type.
// Call Close to free the GPU buffer (it is not reclaimed automatically).
type ResidentQWeight struct {
	handle  unsafe.Pointer // retained MTLBuffer (nil after Close)
	offset  C.size_t
	mapped  bool
	n, k    int
	qt      uint32          // ggml quant type code
	cleanup runtime.Cleanup // frees the buffer if the value is GC'd without an explicit Close
}

const (
	qGroupExpanded uint32 = 1 << iota
	qGroupShortPrefill
)

type quantProjectionStorage struct {
	handle unsafe.Pointer
	offset C.size_t
	k, n   int
	qt     uint32
}

// projectionStorage borrows the encoded buffer without changing its lifetime.
func projectionStorage(weight gpudecode.Weight) (quantProjectionStorage, bool) {
	switch w := weight.(type) {
	case *ResidentQWeight:
		if w != nil {
			return quantProjectionStorage{w.handle, w.offset, w.k, w.n, w.qt}, true
		}
	case *mappedDecodeWeight:
		if w != nil {
			return quantProjectionStorage{w.handle, w.offset, w.k, w.n, w.qt}, true
		}
	default:
		if weight != nil {
			return quantProjectionStorage{}, false
		}
	}
	return quantProjectionStorage{}, true
}

type pendingQGroup struct {
	group *ResidentQGroup
	flags uint32
}

// ResidentQGroup is a Metal-only heterogeneous projection group. It reuses three ordinary
// uploaded or mapped weights for the established decode path and owns one budgeted f16 expansion
// whose columns preserve the segment order. The current user is mixed Q4_K/Q6_K QKV prefill.
type ResidentQGroup struct {
	segments     [3]gpudecode.Weight
	handle       unsafe.Pointer // retained combined f16 MTLBuffer (nil after Close)
	n, k         int
	ready        atomic.Uint32
	cleanup      runtime.Cleanup
	shortPrefill bool
	singleToken  bool
	directOnly   bool
	closed       bool
}

// NewResidentQGroup groups three Q4_K/Q6_K weights with a common K.
// Groups using mapped weights read them directly on small batches. Uploaded
// groups reserve a combined f16 expansion for larger batches. Unsupported
// shapes or insufficient expansion budget return backend.ErrQuantUnsupported.
func NewResidentQGroup(weights ...gpudecode.Weight) (*ResidentQGroup, error) {
	if len(weights) != 3 {
		return nil, fmt.Errorf("metal: resident quant group needs exactly 3 weights, got %d", len(weights))
	}
	k, n := 0, 0
	shortAligned, hasMappedWeight := true, false
	for i, weight := range weights {
		_, mapped := weight.(*mappedDecodeWeight)
		hasMappedWeight = hasMappedWeight || mapped
		w, ok := projectionStorage(weight)
		if !ok {
			return nil, backend.ErrQuantUnsupported
		}
		if w.handle == nil {
			return nil, fmt.Errorf("metal: resident quant group weight %d is nil/closed", i)
		}
		if w.qt != qtQ4_K && w.qt != qtQ6_K {
			return nil, backend.ErrQuantUnsupported
		}
		if i == 0 {
			k = w.k
		} else if w.k != k {
			return nil, fmt.Errorf("metal: resident quant group K mismatch: weight %d has %d, want %d", i, w.k, k)
		}
		if w.n <= 0 || n > int(^uint(0)>>1)-w.n {
			return nil, fmt.Errorf("metal: resident quant group invalid output width at weight %d", i)
		}
		n += w.n
		shortAligned = shortAligned && w.n%8 == 0
	}
	const maxCInt = int(^uint32(0) >> 1)
	if k <= 0 || n <= 0 || k > maxCInt/n/2 {
		return nil, fmt.Errorf("metal: resident quant group expansion %dx%d exceeds bridge limit", k, n)
	}
	g := &ResidentQGroup{n: n, k: k, directOnly: hasMappedWeight}
	copy(g.segments[:], weights)
	g.shortPrefill = n >= 512 && shortAligned && C.mtl_prepare_short_mixed_qkv() != 0
	if g.directOnly {
		if !g.shortPrefill {
			return nil, backend.ErrQuantUnsupported
		}
		return g, nil
	}
	h := C.mtl_qgroup_alloc(C.int(k * n * 2))
	if h == nil {
		return nil, backend.ErrQuantUnsupported
	}
	g.handle = h
	g.singleToken = g.shortPrefill && C.mtl_prepare_mixed_qkv_decode() != 0
	g.cleanup = runtime.AddCleanup(g, func(p unsafe.Pointer) { C.mtl_qgroup_free(p) }, h)
	return g, nil
}

// Close releases the combined f16 expansion. The ordinary segment weights keep their independent
// lifetime and are closed by their owner. Safe to call more than once.
func (g *ResidentQGroup) Close() error {
	g.closed = true
	if g.handle != nil {
		g.cleanup.Stop()
		C.mtl_qgroup_free(g.handle)
		g.handle = nil
	}
	return nil
}

// downloadExpandedF16Bits is the exact-storage test seam for the private combined expansion.
func (g *ResidentQGroup) downloadExpandedF16Bits(dst []uint16) error {
	if g == nil || g.handle == nil {
		return fmt.Errorf("metal: resident quant group is nil/closed")
	}
	if len(dst) > g.k*g.n {
		return fmt.Errorf("metal: resident quant group download len %d > %d", len(dst), g.k*g.n)
	}
	if len(dst) == 0 {
		return nil
	}
	rc := C.mtl_qgroup_download(g.handle, unsafe.Pointer(&dst[0]), C.int(len(dst)*2))
	if rc != 0 {
		return fmt.Errorf("metal: resident quant group download failed (%d)", int(rc))
	}
	return nil
}

// residentRowBytes returns the per-row byte size of a quantized [·,k] weight of ggml type qt, and
// the required alignment (block element count) of k. rowBytes*N is the full resident buffer size.
func residentRowBytes(qt uint32, k int) (rowBytes, align int, ok bool) {
	switch qt {
	case qtQ4_0:
		return (k / 32) * 18, 32, true
	case qtQ4_1:
		return (k / 32) * 20, 32, true
	case qtQ5_0:
		return (k / 32) * 22, 32, true
	case qtQ5_1:
		return (k / 32) * 24, 32, true
	case qtQ8_0:
		return (k / 32) * 34, 32, true
	case qtQ2_K:
		return (k / 256) * 84, 256, true
	case qtQ3_K:
		return (k / 256) * 110, 256, true
	case qtQ4_K:
		return (k / 256) * 144, 256, true
	case qtQ5_K:
		return (k / 256) * 176, 256, true
	case qtQ6_K:
		return (k / 256) * 210, 256, true
	case qtIQ2_XXS:
		return (k / 256) * 66, 256, true
	case qtIQ2_XS:
		return (k / 256) * 74, 256, true
	case qtIQ2_S:
		return (k / 256) * 82, 256, true
	case qtIQ3_XXS:
		return (k / 256) * 98, 256, true
	case qtIQ1_S:
		return (k / 256) * 50, 256, true
	case qtIQ4_NL:
		return (k / 32) * 18, 32, true
	case qtIQ3_S:
		return (k / 256) * 110, 256, true
	case qtIQ4_XS:
		return (k / 256) * 136, 256, true
	case qtIQ1_M:
		return (k / 256) * 56, 256, true
	case qtTQ1_0:
		return (k / 256) * 54, 256, true
	case qtTQ2_0:
		return (k / 256) * 66, 256, true
	case qtMXFP4:
		return (k / 32) * 17, 32, true
	case qtNVFP4:
		return (k / 64) * 36, 64, true
	case qtQ1_0:
		return (k / 128) * 18, 128, true
	case qtF32:
		return k * 4, 1, true
	case qtF16, qtBF16:
		return k * 2, 1, true
	}
	return 0, 0, false
}

// uploadResident uploads a quantized [N,K] weight of ggml type qt to a resident GPU buffer.
func uploadResident(weight []byte, qt uint32, n, k int) (*ResidentQWeight, error) {
	if n <= 0 || k <= 0 || n > math.MaxInt32 || k > math.MaxInt32 || len(weight) > math.MaxInt32 {
		return nil, fmt.Errorf("metal: invalid resident weight shape %dx%d or byte length", n, k)
	}
	rowBytes, align, ok := residentRowBytes(qt, k)
	if !ok {
		return nil, backend.ErrQuantUnsupported
	}
	if k%align != 0 {
		return nil, fmt.Errorf("metal: resident upload K=%d must be a positive multiple of %d", k, align)
	}
	if len(weight)/n != rowBytes || len(weight)%n != 0 {
		return nil, fmt.Errorf("metal: resident upload weight %d bytes != %d", len(weight), n*rowBytes)
	}
	if err := ensureIQGrid(qt); err != nil {
		return nil, err
	}
	h := C.mtl_qweight_upload((*C.uchar)(unsafe.Pointer(&weight[0])), C.int(len(weight)))
	if h == nil {
		return nil, fmt.Errorf("metal: qweight upload failed")
	}
	return newResidentQWeight(unsafe.Pointer(h), 0, qt, n, k, false), nil
}

// MapQuant wraps file-backed weight pages as a shared Metal buffer. The caller
// keeps the file mapping open through the last use and release of the weight.
func (Backend) MapQuant(pages []byte, offset int, qt uint32, n, k int) (backend.ResidentWeight, error) {
	switch qt {
	case qtF16, qtQ4_0, qtQ5_0, qtQ5_1, qtQ8_0, qtQ2_K, qtQ3_K, qtQ4_K, qtQ5_K, qtQ6_K, qtNVFP4, qtBF16:
	default:
		return nil, backend.ErrQuantUnsupported
	}
	page := os.Getpagesize()
	if len(pages) == 0 || len(pages)%page != 0 || offset < 0 || offset%16 != 0 ||
		offset >= len(pages) || uintptr(unsafe.Pointer(&pages[0]))%uintptr(page) != 0 ||
		n <= 0 || k <= 0 || n > math.MaxInt32 || k > math.MaxInt32 {
		return nil, backend.ErrQuantUnsupported
	}
	rowBytes, align, _ := residentRowBytes(qt, k)
	if k%align != 0 || n > (len(pages)-offset)/rowBytes {
		return nil, backend.ErrQuantUnsupported
	}
	start := offset / page * page
	end := offset + n*rowBytes
	if tail := end % page; tail != 0 {
		end += page - tail
	}
	h := C.mtl_map_weight_pages(unsafe.Pointer(&pages[start]), C.size_t(end-start))
	if h == nil {
		return nil, backend.ErrQuantUnsupported
	}
	return newResidentQWeight(h, C.size_t(offset-start), qt, n, k, true), nil
}

func newResidentQWeight(h unsafe.Pointer, offset C.size_t, qt uint32, n, k int, mapped bool) *ResidentQWeight {
	r := &ResidentQWeight{handle: h, offset: offset, mapped: mapped, n: n, k: k, qt: qt}
	// free the GPU buffer if r is collected without an explicit Close (the cleanup captures only
	// the handle, never r, so r stays collectible); Close stops it to avoid a double free.
	r.cleanup = runtime.AddCleanup(r, func(p unsafe.Pointer) { C.mtl_qweight_free(p) }, h)
	return r
}

func ensureIQGrid(qt uint32) error {
	switch qt {
	case qtIQ1_S, qtIQ1_M:
		return ensureIQ1Grid()
	case qtIQ2_XXS, qtIQ2_XS, qtIQ2_S:
		return ensureIQ2Grid(qt)
	case qtIQ3_XXS, qtIQ3_S:
		return ensureIQ3Grid(qt)
	default:
		return nil
	}
}

// UploadQWeightQ8_0 uploads a Q8_0-quantized [N,K] weight (N·(K/32)·34 bytes) to a resident GPU
// buffer for repeated QMatMul. K must be a multiple of 32. Close the result to free it.
func UploadQWeightQ8_0(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtQ8_0, n, k)
}

// UploadQWeightQ4_1 uploads exact GGUF type-3 blocks for the device-resident recorder path.
// Generic Backend.UploadQuant deliberately declines Q4_1 because standalone host-I/O Metal calls
// lose to the M2 ARM64 kernel; nlp/gpu uses this opt-in API to amortize a full decode command.
func UploadQWeightQ4_1(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtQ4_1, n, k)
}

// UploadQWeightIQ4_NL uploads exact GGUF type-20 blocks for the device-resident recorder path.
// Generic Backend.UploadQuant deliberately declines IQ4_NL because standalone host-I/O Metal
// calls lose to the M2 ARM64 kernel; nlp/gpu uses this opt-in API for a full decode command.
func UploadQWeightIQ4_NL(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ4_NL, n, k)
}

// UploadQWeightIQ4_XS uploads exact GGUF type-23 super-blocks for the resident recorder path.
// The generic host-I/O route remains on ARM64 unless its independent benchmark gate wins.
func UploadQWeightIQ4_XS(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ4_XS, n, k)
}

// UploadQWeightIQ2_XXS uploads exact GGUF type-16 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ2_XXS(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ2_XXS, n, k)
}

// UploadQWeightIQ2_XS uploads exact GGUF type-17 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ2_XS(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ2_XS, n, k)
}

// UploadQWeightIQ2_S uploads exact GGUF type-22 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ2_S(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ2_S, n, k)
}

// UploadQWeightTQ1_0 uploads exact GGUF type-34 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightTQ1_0(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtTQ1_0, n, k)
}

// UploadQWeightTQ2_0 uploads exact GGUF type-35 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightTQ2_0(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtTQ2_0, n, k)
}

// UploadQWeightMXFP4 uploads exact GGUF type-39 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightMXFP4(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtMXFP4, n, k)
}

// UploadQWeightQ1_0 uploads exact GGUF type-41 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightQ1_0(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtQ1_0, n, k)
}

// UploadQWeightIQ1_S uploads exact GGUF type-19 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ1_S(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ1_S, n, k)
}

// UploadQWeightIQ1_M uploads exact GGUF type-29 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ1_M(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ1_M, n, k)
}

// UploadQWeightIQ3_XXS uploads exact GGUF type-18 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ3_XXS(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ3_XXS, n, k)
}

// UploadQWeightIQ3_S uploads exact GGUF type-21 blocks for the resident recorder path.
// The generic host-input/output route remains on the fused ARM64 implementation.
func UploadQWeightIQ3_S(weight []byte, n, k int) (*ResidentQWeight, error) {
	return uploadResident(weight, qtIQ3_S, n, k)
}

// QMatMul computes y[M,N] = x[M,K] · dequant(W)ᵀ using the resident weight — only x is uploaded.
func (r *ResidentQWeight) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	if r.handle == nil {
		return nil, fmt.Errorf("metal: resident weight already closed")
	}
	if x.Ndim() != 2 || x.Shape()[1] != r.k {
		return nil, fmt.Errorf("metal: resident QMatMul x must be [M,%d], got %v", r.k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: resident QMatMul is f32-only, got %v", x.Dtype())
	}
	m := x.Shape()[0]
	// Reject decode and small batches before allocating a discarded result.
	if r.qt == qtF16 && m > 0 && (m < 32 || r.n < 128) {
		return nil, backend.ErrQuantUnsupported
	}
	out := tensor.New(tensor.F32, tensor.Shape{m, r.n})
	if m == 0 || r.n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_resident(
		(*C.float)(&xc.Storage().F32()[0]),
		r.handle, r.offset,
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(r.k), C.int(r.n), C.int(r.qt), boolToCInt(r.mapped),
	)
	runtime.KeepAlive(r)
	if rc == 1 {
		return nil, backend.ErrQuantUnsupported
	}
	if rc != 0 {
		return nil, fmt.Errorf("metal: resident QMatMul failed (code %d)", int(rc))
	}
	return out, nil
}

// Close frees the resident GPU buffer. Safe to call more than once. Optional — an un-closed
// weight is freed by a runtime cleanup when it becomes unreachable — but Close releases the GPU
// memory promptly.
func (r *ResidentQWeight) Close() error {
	if r.handle != nil {
		r.cleanup.Stop() // don't let the cleanup double-free
		C.mtl_qweight_free(r.handle)
		r.handle = nil
	}
	return nil
}

// CanReducePrefillRows reports whether this projection can compute a trailing
// tile in the same precision as the full batch on the current Metal device.
func (r *ResidentQWeight) CanReducePrefillRows(rows, tile int) bool {
	return r != nil && r.handle != nil && rows <= math.MaxInt32 && rows > tile && tile > 0 &&
		C.mtl_can_reduce_prefill_rows(C.int(rows), C.int(tile), C.int(r.k), C.int(r.n), C.int(r.qt)) != 0
}

// QMatMulQ4_K computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q4_K-quantized [N,K] matrix (row-major, K/256 super-blocks of 144 bytes, §R100) dequantized
// in-kernel — the DOMINANT real-world quant (the bulk of Q4_K_M models) run on Metal without
// materializing the full-precision weights (§T138). K must be a multiple of 256 and weight
// must be N·(K/256)·144 bytes. Accumulation is f32 (the reference gguf.QMatMul is f64), so
// results match it within a crossTol, not bit-exactly (§V11).
func QMatMulQ4_K(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ4_K x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ4_K is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_K K=%d must be a positive multiple of 256", k)
	}
	nsb := k / 256
	if len(weight) != n*nsb*144 {
		return nil, fmt.Errorf("metal: QMatMulQ4_K weight %d bytes != %d (N·K/256·144)", len(weight), n*nsb*144)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q4k(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ4_K failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ6_K computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q6_K-quantized [N,K] matrix (row-major, K/256 super-blocks of 210 bytes, §R99) dequantized
// in-kernel — the higher-precision tensors of Q4_K_M models (attn_v/ffn_down/output) run on
// Metal (§T140). K must be a multiple of 256 and weight must be N·(K/256)·210 bytes.
// Accumulation is f32 (the reference gguf.QMatMul is f64), so results match within a crossTol.
func QMatMulQ6_K(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ6_K x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ6_K is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ6_K K=%d must be a positive multiple of 256", k)
	}
	nsb := k / 256
	if len(weight) != n*nsb*210 {
		return nil, fmt.Errorf("metal: QMatMulQ6_K weight %d bytes != %d (N·K/256·210)", len(weight), n*nsb*210)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q6k(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ6_K failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ5_K computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q5_K-quantized [N,K] matrix (row-major, K/256 super-blocks of 176 bytes, §R102) dequantized
// in-kernel — the Q5_K_M weight format run on Metal (§T143). K must be a multiple of 256 and
// weight must be N·(K/256)·176 bytes. Accumulation is f32 (the reference gguf.QMatMul is f64),
// so results match within a crossTol.
func QMatMulQ5_K(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ5_K x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ5_K is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ5_K K=%d must be a positive multiple of 256", k)
	}
	nsb := k / 256
	if len(weight) != n*nsb*176 {
		return nil, fmt.Errorf("metal: QMatMulQ5_K weight %d bytes != %d (N·K/256·176)", len(weight), n*nsb*176)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q5k(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ5_K failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ2_K computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q2_K-quantized [N,K] matrix (row-major, K/256 super-blocks of 84 bytes, §R104) dequantized
// in-kernel — the smallest quant, run on Metal (§T145). K must be a multiple of 256 and weight
// must be N·(K/256)·84 bytes. Accumulation is f32 (the reference gguf.QMatMul is f64), so
// results match within a crossTol.
func QMatMulQ2_K(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ2_K x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ2_K is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ2_K K=%d must be a positive multiple of 256", k)
	}
	nsb := k / 256
	if len(weight) != n*nsb*84 {
		return nil, fmt.Errorf("metal: QMatMulQ2_K weight %d bytes != %d (N·K/256·84)", len(weight), n*nsb*84)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q2k(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ2_K failed (code %d)", int(rc))
	}
	return out, nil
}

// QMatMulQ3_K computes y[M,N] = x[M,K] · dequant(weight)ᵀ on the GPU, where weight is a
// Q3_K-quantized [N,K] matrix (row-major, K/256 super-blocks of 110 bytes, §R103) dequantized
// in-kernel — the Q3_K_M weight format run on Metal (§T147). K must be a multiple of 256 and
// weight must be N·(K/256)·110 bytes. Accumulation is f32 (the reference gguf.QMatMul is f64),
// so results match within a crossTol.
func QMatMulQ3_K(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != k {
		return nil, fmt.Errorf("metal: QMatMulQ3_K x must be [M,%d], got %v", k, x.Shape())
	}
	if x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: QMatMulQ3_K is f32-only, got %v", x.Dtype())
	}
	if k <= 0 || k%256 != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ3_K K=%d must be a positive multiple of 256", k)
	}
	nsb := k / 256
	if len(weight) != n*nsb*110 {
		return nil, fmt.Errorf("metal: QMatMulQ3_K weight %d bytes != %d (N·K/256·110)", len(weight), n*nsb*110)
	}
	m := x.Shape()[0]
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	rc := C.mtl_qmatmul_q3k(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.uchar)(unsafe.Pointer(&weight[0])),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: QMatMulQ3_K failed (code %d)", int(rc))
	}
	return out, nil
}

func (Backend) Kernel(op backend.Op, dtype tensor.Dtype) (backend.Kernel, bool) {
	if dtype == tensor.F32 {
		switch op {
		case backend.OpMatMul:
			return matmulF32, true
		case backend.OpMHA:
			return mhaF32, true
		case backend.OpFlashAttn:
			return flashAttnF32, true
		case backend.OpRetention:
			return retentionF32, true
		case backend.OpRetentionBackward:
			return retentionBackwardF32, true
		case backend.OpMHABackward:
			return mhaBackwardF32, true
		case backend.OpConv2D:
			return conv2dF32, true
		case backend.OpGridSample:
			return gridSampleF32, true
		case backend.OpReflectPad2D:
			return reflectPad2dF32, true
		case backend.OpUpsample2D:
			return resize2dF32, true
		case backend.OpMaxPool2D:
			return maxPool2dF32, true
		case backend.OpRFFT2:
			return realFFTKernel(false), true
		case backend.OpIRFFT2:
			return realFFTKernel(true), true
		case backend.OpConvTranspose2D:
			return convTranspose2dKernel, true
		case backend.OpConv2DBackward:
			return conv2dBackwardF32, true
		case backend.OpRMSNorm:
			return rmsnormF32, true
		case backend.OpRMSNormBackward:
			return rmsnormBackwardF32, true
		case backend.OpRoPE:
			return ropeKernelF32(backend.OpRoPE, false), true
		case backend.OpRoPEBackward:
			return ropeKernelF32(backend.OpRoPEBackward, true), true
		case backend.OpSoftmax:
			return softmaxF32, true
		case backend.OpCrossEntropy:
			return crossentropyF32, true
		case backend.OpEmbed:
			return embedF32, true
		case backend.OpCrossEntropyBackward:
			return crossentropyBackwardF32, true
		case backend.OpEmbedBackward:
			return embedBackwardF32, true
		case backend.OpLayerNorm:
			return layernormF32, true
		case backend.OpLayerNormBackward:
			return layernormBackwardF32, true
		case backend.OpPreNormFFN:
			return preNormFFNF32, true
		case backend.OpPreNormFFNBackward:
			return preNormFFNBackwardF32, true
		case backend.OpPreNormAttention:
			return preNormAttentionF32, true
		case backend.OpPreNormAttentionBackward:
			return preNormAttentionBackwardF32, true
		case backend.OpPreNormTransformerBlock:
			return preNormTransformerBlockF32, true
		case backend.OpPreNormTransformerBlockBackward:
			return preNormTransformerBlockBackwardF32, true
		case backend.OpPreNormTransformerStack:
			return preNormTransformerStackF32, true
		case backend.OpPreNormTransformerStackBackward:
			return preNormTransformerStackBackwardF32, true
		case backend.OpLayerNormSequenceClassifier:
			return layerNormSequenceClassifierF32, true
		case backend.OpLayerNormSequenceClassifierBackward:
			return layerNormSequenceClassifierBackwardF32, true
		case backend.OpPatchEmbedSequence:
			return patchEmbedSequenceF32, true
		case backend.OpPatchEmbedSequenceBackward:
			return patchEmbedSequenceBackwardF32, true
		case backend.OpNeg:
			return unaryF32(backend.OpNeg, unaryNeg), true
		case backend.OpExp:
			return unaryF32(backend.OpExp, unaryExp), true
		case backend.OpLog:
			return unaryF32(backend.OpLog, unaryLog), true
		case backend.OpTanh:
			return unaryF32(backend.OpTanh, unaryTanh), true
		case backend.OpReLU:
			return unaryF32(backend.OpReLU, unaryReLU), true
		case backend.OpSigmoid:
			return unaryF32(backend.OpSigmoid, unarySigmoid), true
		case backend.OpSiLU:
			return unaryF32(backend.OpSiLU, unarySiLU), true
		case backend.OpSqrt:
			return unaryF32(backend.OpSqrt, unarySqrt), true
		case backend.OpAbs:
			return unaryF32(backend.OpAbs, unaryAbs), true
		case backend.OpGELU:
			return unaryF32(backend.OpGELU, unaryGELU), true
		case backend.OpAddBias:
			return addBiasF32, true
		case backend.OpGELUBackward:
			return geluBackwardF32, true
		case backend.OpSiLUBackward:
			return siluBackwardF32, true
		case backend.OpAddBiasBackward:
			return addBiasBackwardF32, true
		case backend.OpAdd:
			if _, ok := cpuPrefers(backend.OpAdd, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpAdd, binaryAdd), true
		case backend.OpSub:
			if _, ok := cpuPrefers(backend.OpSub, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpSub, binarySub), true
		case backend.OpMul:
			if _, ok := cpuPrefers(backend.OpMul, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpMul, binaryMul), true
		case backend.OpDiv:
			if _, ok := cpuPrefers(backend.OpDiv, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpDiv, binaryDiv), true
		case backend.OpMaximum:
			if _, ok := cpuPrefers(backend.OpMaximum, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpMaximum, binaryMax), true
		case backend.OpMinimum:
			if _, ok := cpuPrefers(backend.OpMinimum, dtype); ok {
				return nil, false
			}
			return binaryF32(backend.OpMinimum, binaryMin), true
		}
	}
	return nil, false // everything else: fallback to Pure-Go (§I4)
}

// unary op selectors — MUST match the switch in kUnarySource (metal_bridge.m).
const (
	unaryNeg     = 0
	unaryExp     = 1
	unaryLog     = 2
	unaryTanh    = 3
	unaryReLU    = 4
	unarySigmoid = 5
	unarySiLU    = 6
	unarySqrt    = 7
	unaryAbs     = 8
	unaryGELU    = 9
)

// binary op selectors — MUST match the switch in kBinarySource (metal_bridge.m).
const (
	binaryAdd = 0
	binarySub = 1
	binaryMul = 2
	binaryDiv = 3
	binaryMax = 4
	binaryMin = 5
)

// unaryF32 selects the measured execution side for a synchronous host-resident
// unary op. The direct Metal control remains the default outside the frozen
// Apple-Silicon build/operation/layout/size matrix.
func unaryF32(op backend.Op, sel int) backend.Kernel {
	direct := unaryMetalF32(op, sel)
	if op == backend.OpGELU || op == backend.OpSiLU {
		return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
			if hostSIMDActivationCandidate(in, 1) {
				if cpu, ok := cpuPrefers(op, tensor.F32); ok {
					return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), op, in, attrs)
				}
			}
			return direct(ctx, in, attrs)
		}
	}
	maxElements := measuredHostUnaryMaxElements(op)
	if maxElements == 0 {
		return direct
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		if measuredHostUnaryCandidate(in, maxElements) {
			if cpu, ok := cpuPrefers(op, tensor.F32); ok {
				return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), op, in, attrs)
			}
		}
		return direct(ctx, in, attrs)
	}
}

const (
	maxHostUnaryTinyElements  = 2048
	maxHostUnaryBroadElements = 1024 * 4096
	maxHostUnaryReLUElements  = maxHostUnaryBroadElements
	maxHostUnaryAbsElements   = 4096 * 4096
	maxHostUnaryNegElements   = 4096 * 4096
)

// measuredHostUnaryCandidate excludes views because their materialization cost
// was not present in the frozen route matrix. The direct Metal implementation
// retains validation and reference fallbacks for every rejected case.
func measuredHostUnaryCandidate(in []*tensor.Tensor, maxElements int) bool {
	if maxElements <= 0 || len(in) != 1 || in[0] == nil {
		return false
	}
	x := in[0]
	return x.Dtype() == tensor.F32 && x.Numel() > 0 && x.Numel() <= maxElements &&
		x.IsContiguous() && x.Offset() == 0
}

// unaryMetalF32 is the incumbent synchronous upload → Metal unary → download route.
// Keeping it isolated gives route benchmarks a mutation-resistant same-binary control.
func unaryMetalF32(op backend.Op, sel int) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		refFallback := func() ([]*tensor.Tensor, error) {
			return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), op, in, attrs)
		}
		if len(in) != 1 {
			return nil, fmt.Errorf("metal: unary op wants 1 input, got %d", len(in))
		}
		x := in[0]
		n := x.Numel()
		if x.Dtype() != tensor.F32 || n == 0 {
			return refFallback()
		}
		xc := x.Contiguous()
		out := tensor.New(tensor.F32, x.Shape())
		rc := C.mtl_unary_f32(
			(*C.float)(&xc.Storage().F32()[0]),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(n), C.int(sel),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: unary op failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
}

// binaryF32 returns a GPU kernel for a same-shape binary elementwise op (one Metal thread
// per element, selected by `sel`). Only equal-shaped f32 inputs run on the GPU —
// broadcasting and non-f32 fall back to the reference (§I4) — covering the FFN's SiLU⊙up
// gate and transformer residual adds without a CPU round-trip.
func binaryF32(op backend.Op, sel int) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		refFallback := func() ([]*tensor.Tensor, error) {
			return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), op, in, attrs)
		}
		if len(in) != 2 {
			return nil, fmt.Errorf("metal: binary op wants 2 inputs, got %d", len(in))
		}
		a, b := in[0], in[1]
		n := a.Numel()
		// ADR-0008 (§T534): per-op memory-bound elementwise NEVER pays on host-resident
		// tensors — the up/down transfer plus dispatch latency dwarfs a single CPU pass
		// (profile: 0.41ms/call for a 512KB add vs ~30µs on cpu; routing binaries to the
		// cpu backend measured +10.8% on the full metal training step). The GPU kernel
		// stays as the fallback when no cpu backend is registered (resident/recorder
		// paths have their own fused ops and never come through here).
		if cpu, ok := cpuPrefers(op, a.Dtype()); ok {
			// strip the recorder: the OUTER Execute records this op onto the tape;
			// re-dispatching with the recorder attached would record it TWICE and
			// double the op's gradients (§B49 — caught by the full sweep's tight
			// trained-model bars, invisible to shape/parity suites).
			return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), op, in, attrs)
		}
		if a.Dtype() != tensor.F32 || b.Dtype() != tensor.F32 || !a.Shape().Equal(b.Shape()) || n == 0 {
			return refFallback()
		}
		ac, bc := a.Contiguous(), b.Contiguous()
		out := tensor.New(tensor.F32, a.Shape())
		rc := C.mtl_binary_f32(
			(*C.float)(&ac.Storage().F32()[0]),
			(*C.float)(&bc.Storage().F32()[0]),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(n), C.int(sel),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: binary op failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
}

// maxHostBiasElements is the upper edge of the frozen M2 route matrix. The
// optimized CPU broadcast won all three campaigns through this size; larger
// tensors retain direct Metal until separately measured.
const maxHostBiasElements = 2048 * 4096

// addBiasF32 selects the measured synchronous host-resident route for
// O[i,j] = X[i,j] + B[j]. The direct Metal implementation remains isolated in
// addBiasMetalF32 as a mutation-proven same-binary control and as the unmeasured
// large-shape fallback.
func addBiasF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) == 2 {
		x, b := in[0], in[1]
		if x.Dtype() == tensor.F32 && b.Dtype() == tensor.F32 && x.Ndim() == 2 && b.Ndim() == 1 &&
			x.Shape()[0] > 0 && x.Shape()[1] > 0 && b.Shape()[0] == x.Shape()[1] && x.Numel() <= maxHostBiasElements {
			if cpu, ok := cpuPrefers(backend.OpAddBias, tensor.F32); ok {
				return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), backend.OpAddBias, in, attrs)
			}
		}
	}
	return addBiasMetalF32(ctx, in, attrs)
}

// addBiasMetalF32 is the incumbent synchronous upload → Metal add → download route.
// x rank-2, bias rank-1 [cols]; anything else falls back to the reference (§I4).
func addBiasMetalF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpAddBias, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: addbias wants (x, bias), got %d inputs", len(in))
	}
	x, b := in[0], in[1]
	if x.Dtype() != tensor.F32 || b.Dtype() != tensor.F32 || x.Ndim() != 2 || b.Ndim() != 1 {
		return refFallback()
	}
	rows, n := x.Shape()[0], x.Shape()[1]
	if b.Shape()[0] != n || rows == 0 || n == 0 {
		return refFallback()
	}
	xc, bc := x.Contiguous(), b.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_addbias_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&bc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: addbias failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// maxHostBiasGradElements is the upper edge of the frozen M2 route matrix. The
// optimized CPU reduction won the stable pilot through this size; larger tensors
// retain direct Metal until separately measured.
const maxHostBiasGradElements = 512 * 4096

// addBiasBackwardF32 selects the measured synchronous host-resident route for
// dbias[j] = Σ_i g[i,j]. The direct Metal implementation remains isolated in
// addBiasBackwardMetalF32 as a mutation-proven same-binary control and as the
// unmeasured large-shape fallback.
func addBiasBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) == 1 {
		g := in[0]
		if g.Dtype() == tensor.F32 && g.Ndim() == 2 && g.Shape()[0] > 0 && g.Shape()[1] > 0 && g.Numel() <= maxHostBiasGradElements {
			if cpu, ok := cpuPrefers(backend.OpAddBiasBackward, tensor.F32); ok {
				return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), backend.OpAddBiasBackward, in, attrs)
			}
		}
	}
	return addBiasBackwardMetalF32(ctx, in, attrs)
}

// addBiasBackwardMetalF32 is the incumbent upload → Metal reduction → download route.
func addBiasBackwardMetalF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpAddBiasBackward, in, attrs)
	}
	if len(in) != 1 {
		return nil, fmt.Errorf("metal: addbias-backward wants (g), got %d inputs", len(in))
	}
	g := in[0]
	if g.Dtype() != tensor.F32 || g.Ndim() != 2 {
		return refFallback()
	}
	rows, n := g.Shape()[0], g.Shape()[1]
	if rows == 0 || n == 0 {
		return refFallback()
	}
	gc := g.Contiguous()
	out := tensor.New(tensor.F32, tensor.Shape{n})
	rc := C.mtl_addbias_backward_f32(
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: addbias-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// maxHostSIMDActivationElements is the upper edge of the frozen M2 Pro route
// matrix. The typed arm64 NEON kernels won all 84 medians across three isolated
// campaigns through this size. Larger and unmeasured strided tensors retain
// direct Metal.
const maxHostSIMDActivationElements = 1024 * 4096

// hostSIMDActivationCandidate gates the measured host-resident activation
// route. Its build-time flag is true only on darwin/arm64 GOEXPERIMENT=simd;
// default builds therefore preserve direct Metal even though the CPU backend
// registers slower scalar forward kernels there.
func hostSIMDActivationCandidate(in []*tensor.Tensor, arity int) bool {
	if !hostSIMDActivationRouteEnabled || len(in) != arity {
		return false
	}
	x := in[0]
	if x.Dtype() != tensor.F32 || x.Numel() == 0 || x.Numel() > maxHostSIMDActivationElements ||
		!x.IsContiguous() || x.Offset() != 0 {
		return false
	}
	return arity == 1 || (in[1].Dtype() == tensor.F32 && in[1].Shape().Equal(x.Shape()) &&
		in[1].IsContiguous() && in[1].Offset() == 0)
}

// geluBackwardF32 selects the execution side for dx = g·gelu'(x).
func geluBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if hostSIMDActivationCandidate(in, 2) {
		if cpu, ok := cpuPrefers(backend.OpGELUBackward, tensor.F32); ok {
			return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), backend.OpGELUBackward, in, attrs)
		}
	}
	return geluBackwardMetalF32(ctx, in, attrs)
}

// geluBackwardMetalF32 is the incumbent synchronous upload → Metal VJP → download route.
// in = (x, g), same shape.
func geluBackwardMetalF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpGELUBackward, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: gelu-backward wants (x, g), got %d inputs", len(in))
	}
	x, g := in[0], in[1]
	n := x.Numel()
	if x.Dtype() != tensor.F32 || g.Dtype() != tensor.F32 || !g.Shape().Equal(x.Shape()) || n == 0 {
		return refFallback()
	}
	xc, gc := x.Contiguous(), g.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_gelu_backward_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: gelu-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// siluBackwardF32 selects the execution side for dx = g·silu'(x).
func siluBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if hostSIMDActivationCandidate(in, 2) {
		if cpu, ok := cpuPrefers(backend.OpSiLUBackward, tensor.F32); ok {
			return backend.Execute(ctx.WithBackend(cpu).WithRecorder(nil), backend.OpSiLUBackward, in, attrs)
		}
	}
	return siluBackwardMetalF32(ctx, in, attrs)
}

// siluBackwardMetalF32 is the incumbent synchronous upload → Metal VJP → download route.
// in = (x, g), same shape.
func siluBackwardMetalF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpSiLUBackward, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: silu-backward wants (x, g), got %d inputs", len(in))
	}
	x, g := in[0], in[1]
	n := x.Numel()
	if x.Dtype() != tensor.F32 || g.Dtype() != tensor.F32 || !g.Shape().Equal(x.Shape()) || n == 0 {
		return refFallback()
	}
	xc, gc := x.Contiguous(), g.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_silu_backward_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(n),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: silu-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// layernormBackwardF32 computes the LayerNorm gradient on the GPU (§R35): (x,gamma,g) →
// (dx, dgamma, dbeta), one Metal thread per row (dx per-row, dgamma/dbeta via float atomics).
// It makes LayerNorm TRAINING run on the GPU. f32-only; empty tensors fall back to the ref (§I4).
func layernormBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpLayerNormBackward, in, attrs)
	}
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: layernorm-backward wants (x, gamma, g), got %d inputs", len(in))
	}
	x, gamma, g := in[0], in[1], in[2]
	if x.Dtype() != tensor.F32 || gamma.Dtype() != tensor.F32 || g.Dtype() != tensor.F32 || x.Ndim() < 1 {
		return refFallback()
	}
	d := x.Shape()[x.Ndim()-1]
	if gamma.Ndim() != 1 || gamma.Shape()[0] != d || !g.Shape().Equal(x.Shape()) {
		return nil, fmt.Errorf("metal: layernorm-backward gamma [%d]/g %v mismatch x %v", d, g.Shape(), x.Shape())
	}
	rows := 0
	if d > 0 {
		rows = x.Numel() / d
	}
	if rows == 0 || d == 0 {
		return refFallback()
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	xc, gc, gupc := x.Contiguous(), gamma.Contiguous(), g.Contiguous()
	dx := tensor.New(tensor.F32, x.Shape())
	dgamma := tensor.New(tensor.F32, gamma.Shape()) // zero-init atomic accumulators
	dbeta := tensor.New(tensor.F32, gamma.Shape())
	rc := C.mtl_layernorm_backward_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&gupc.Storage().F32()[0]),
		(*C.float)(&dx.Storage().F32()[0]),
		(*C.float)(&dgamma.Storage().F32()[0]),
		(*C.float)(&dbeta.Storage().F32()[0]),
		C.int(rows), C.int(d), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: layernorm-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dx, dgamma, dbeta}, nil
}

func preNormFFNMetalGeometry(in []*tensor.Tensor, backward bool) (rows, dim, hidden int, ok bool) {
	want := 7
	if backward {
		want = 8
	}
	if len(in) != want {
		return 0, 0, 0, false
	}
	for _, t := range in {
		if t == nil || t.Dtype() != tensor.F32 || !t.IsContiguous() || t.Offset() != 0 {
			return 0, 0, 0, false
		}
	}
	x, gamma, beta, w1, b1, w2, b2 := in[0], in[1], in[2], in[3], in[4], in[5], in[6]
	if x.Ndim() != 2 || x.Shape()[0] == 0 || x.Shape()[1] == 0 {
		return 0, 0, 0, false
	}
	rows, dim = x.Shape()[0], x.Shape()[1]
	if gamma.Ndim() != 1 || gamma.Shape()[0] != dim || beta.Ndim() != 1 || beta.Shape()[0] != dim ||
		w1.Ndim() != 2 || w1.Shape()[0] != dim || w1.Shape()[1] == 0 {
		return 0, 0, 0, false
	}
	hidden = w1.Shape()[1]
	if b1.Ndim() != 1 || b1.Shape()[0] != hidden || w2.Ndim() != 2 || w2.Shape()[0] != hidden || w2.Shape()[1] != dim ||
		b2.Ndim() != 1 || b2.Shape()[0] != dim || backward && !in[7].Shape().Equal(x.Shape()) {
		return 0, 0, 0, false
	}
	return rows, dim, hidden, true
}

// preNormFFNF32 executes the complete pre-LayerNorm exact-GELU FFN residual in one
// cached MPSGraph submission. Unsupported layouts retain the reference contract.
func preNormFFNF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormFFN, in, attrs)
	}
	rows, dim, hidden, ok := preNormFFNMetalGeometry(in, false)
	if !ok {
		return refFallback()
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	out := tensor.New(tensor.F32, in[0].Shape())
	rc := C.mtl_prenorm_ffn_f32(
		(*C.float)(&in[0].Storage().F32()[0]),
		(*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]),
		(*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]),
		(*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(hidden), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-ffn failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// preNormFFNBackwardF32 recomputes the boundary inside one cached MPSGraph and
// returns gradients for all seven differentiable inputs in one submission.
func preNormFFNBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormFFNBackward, in, attrs)
	}
	rows, dim, hidden, ok := preNormFFNMetalGeometry(in, true)
	if !ok {
		return refFallback()
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	dx := tensor.New(tensor.F32, in[0].Shape())
	dgamma := tensor.New(tensor.F32, in[1].Shape())
	dbeta := tensor.New(tensor.F32, in[2].Shape())
	dw1 := tensor.New(tensor.F32, in[3].Shape())
	db1 := tensor.New(tensor.F32, in[4].Shape())
	dw2 := tensor.New(tensor.F32, in[5].Shape())
	db2 := tensor.New(tensor.F32, in[6].Shape())
	rc := C.mtl_prenorm_ffn_backward_f32(
		(*C.float)(&in[0].Storage().F32()[0]),
		(*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]),
		(*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]),
		(*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]),
		(*C.float)(&in[7].Storage().F32()[0]),
		(*C.float)(&dx.Storage().F32()[0]),
		(*C.float)(&dgamma.Storage().F32()[0]),
		(*C.float)(&dbeta.Storage().F32()[0]),
		(*C.float)(&dw1.Storage().F32()[0]),
		(*C.float)(&db1.Storage().F32()[0]),
		(*C.float)(&dw2.Storage().F32()[0]),
		(*C.float)(&db2.Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(hidden), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-ffn-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dx, dgamma, dbeta, dw1, db1, dw2, db2}, nil
}

func preNormAttentionMetalGeometry(in []*tensor.Tensor, attrs backend.PreNormAttentionAttrs, backward bool) (rows, dim, batch, seq, heads int, ok bool) {
	want := 7
	if backward {
		want = 8
	}
	if len(in) != want {
		return 0, 0, 0, 0, 0, false
	}
	for _, t := range in {
		if t == nil || t.Dtype() != tensor.F32 || !t.IsContiguous() || t.Offset() != 0 {
			return 0, 0, 0, 0, 0, false
		}
	}
	x, gamma, beta := in[0], in[1], in[2]
	if x.Ndim() != 2 || x.Shape()[0] == 0 || x.Shape()[1] == 0 {
		return 0, 0, 0, 0, 0, false
	}
	rows, dim = x.Shape()[0], x.Shape()[1]
	attrs = attrs.WithDefaults()
	batch, heads = attrs.Batch, attrs.Heads
	if batch <= 0 || rows%batch != 0 || heads <= 0 || dim%heads != 0 {
		return 0, 0, 0, 0, 0, false
	}
	seq = rows / batch
	if gamma.Ndim() != 1 || gamma.Shape()[0] != dim || beta.Ndim() != 1 || beta.Shape()[0] != dim {
		return 0, 0, 0, 0, 0, false
	}
	for _, w := range in[3:7] {
		if w.Ndim() != 2 || w.Shape()[0] != dim || w.Shape()[1] != dim {
			return 0, 0, 0, 0, 0, false
		}
	}
	if backward && !in[7].Shape().Equal(x.Shape()) {
		return 0, 0, 0, 0, 0, false
	}
	return rows, dim, batch, seq, heads, true
}

func preNormAttentionF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormAttention, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormAttentionAttrs)
	rows, dim, batch, seq, heads, ok := preNormAttentionMetalGeometry(in, pa, false)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := tensor.New(tensor.F32, in[0].Shape())
	rc := C.mtl_prenorm_attention_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(batch), C.int(seq), C.int(heads), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-attention failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func preNormAttentionBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormAttentionBackward, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormAttentionAttrs)
	rows, dim, batch, seq, heads, ok := preNormAttentionMetalGeometry(in, pa, true)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := make([]*tensor.Tensor, 7)
	for i := range out {
		out[i] = tensor.New(tensor.F32, in[i].Shape())
	}
	rc := C.mtl_prenorm_attention_backward_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]), (*C.float)(&in[7].Storage().F32()[0]),
		(*C.float)(&out[0].Storage().F32()[0]), (*C.float)(&out[1].Storage().F32()[0]),
		(*C.float)(&out[2].Storage().F32()[0]), (*C.float)(&out[3].Storage().F32()[0]),
		(*C.float)(&out[4].Storage().F32()[0]), (*C.float)(&out[5].Storage().F32()[0]),
		(*C.float)(&out[6].Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(batch), C.int(seq), C.int(heads), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-attention-backward failed (code %d)", int(rc))
	}
	return out, nil
}

func preNormTransformerBlockMetalGeometry(in []*tensor.Tensor, attrs backend.PreNormTransformerBlockAttrs, backward bool) (rows, dim, hidden, batch, seq, heads int, ok bool) {
	want := 13
	if backward {
		want = 14
	}
	if len(in) != want {
		return 0, 0, 0, 0, 0, 0, false
	}
	attrs = attrs.WithDefaults()
	rows, dim, batch, seq, heads, ok = preNormAttentionMetalGeometry(in[:7], backend.PreNormAttentionAttrs{
		Heads: attrs.Heads, Batch: attrs.Batch, Eps: attrs.Eps1,
	}, false)
	if !ok {
		return 0, 0, 0, 0, 0, 0, false
	}
	ffnInputs := []*tensor.Tensor{in[0], in[7], in[8], in[9], in[10], in[11], in[12]}
	if backward {
		ffnInputs = append(ffnInputs, in[13])
	}
	ffnRows, ffnDim, hidden, ok := preNormFFNMetalGeometry(ffnInputs, backward)
	if !ok || ffnRows != rows || ffnDim != dim {
		return 0, 0, 0, 0, 0, 0, false
	}
	return rows, dim, hidden, batch, seq, heads, true
}

func preNormTransformerBlockF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormTransformerBlock, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormTransformerBlockAttrs)
	rows, dim, hidden, batch, seq, heads, ok := preNormTransformerBlockMetalGeometry(in, pa, false)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := tensor.New(tensor.F32, in[0].Shape())
	rc := C.mtl_prenorm_transformer_block_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]), (*C.float)(&in[7].Storage().F32()[0]),
		(*C.float)(&in[8].Storage().F32()[0]), (*C.float)(&in[9].Storage().F32()[0]),
		(*C.float)(&in[10].Storage().F32()[0]), (*C.float)(&in[11].Storage().F32()[0]),
		(*C.float)(&in[12].Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(hidden), C.int(batch), C.int(seq), C.int(heads),
		C.float(pa.Eps1), C.float(pa.Eps2),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-transformer-block failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func preNormTransformerBlockBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormTransformerBlockBackward, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormTransformerBlockAttrs)
	rows, dim, hidden, batch, seq, heads, ok := preNormTransformerBlockMetalGeometry(in, pa, true)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := make([]*tensor.Tensor, 13)
	for i := range out {
		out[i] = tensor.New(tensor.F32, in[i].Shape())
	}
	rc := C.mtl_prenorm_transformer_block_backward_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&in[6].Storage().F32()[0]), (*C.float)(&in[7].Storage().F32()[0]),
		(*C.float)(&in[8].Storage().F32()[0]), (*C.float)(&in[9].Storage().F32()[0]),
		(*C.float)(&in[10].Storage().F32()[0]), (*C.float)(&in[11].Storage().F32()[0]),
		(*C.float)(&in[12].Storage().F32()[0]), (*C.float)(&in[13].Storage().F32()[0]),
		(*C.float)(&out[0].Storage().F32()[0]), (*C.float)(&out[1].Storage().F32()[0]),
		(*C.float)(&out[2].Storage().F32()[0]), (*C.float)(&out[3].Storage().F32()[0]),
		(*C.float)(&out[4].Storage().F32()[0]), (*C.float)(&out[5].Storage().F32()[0]),
		(*C.float)(&out[6].Storage().F32()[0]), (*C.float)(&out[7].Storage().F32()[0]),
		(*C.float)(&out[8].Storage().F32()[0]), (*C.float)(&out[9].Storage().F32()[0]),
		(*C.float)(&out[10].Storage().F32()[0]), (*C.float)(&out[11].Storage().F32()[0]),
		(*C.float)(&out[12].Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(hidden), C.int(batch), C.int(seq), C.int(heads),
		C.float(pa.Eps1), C.float(pa.Eps2),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-transformer-block-backward failed (code %d)", int(rc))
	}
	return out, nil
}

func preNormTransformerStackMetalGeometry(in []*tensor.Tensor, attrs backend.PreNormTransformerStackAttrs, backward bool) (rows, dim, hidden, batch, seq, heads, depth int, ok bool) {
	attrs = attrs.WithDefaults()
	depth = attrs.Depth
	if depth < 2 || depth > 8 {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	want := 1 + 12*depth
	if backward {
		want++
	}
	if len(in) != want {
		return 0, 0, 0, 0, 0, 0, 0, false
	}
	for block := 0; block < depth; block++ {
		base := 1 + 12*block
		blockInputs := make([]*tensor.Tensor, 13, 14)
		blockInputs[0] = in[0]
		copy(blockInputs[1:], in[base:base+12])
		if backward {
			blockInputs = append(blockInputs, in[len(in)-1])
		}
		blockRows, blockDim, blockHidden, blockBatch, blockSeq, blockHeads, valid :=
			preNormTransformerBlockMetalGeometry(blockInputs, backend.PreNormTransformerBlockAttrs{
				Heads: attrs.Heads, Batch: attrs.Batch, Eps1: attrs.Eps1, Eps2: attrs.Eps2,
			}, backward)
		if !valid {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
		if block == 0 {
			rows, dim, hidden, batch, seq, heads = blockRows, blockDim, blockHidden, blockBatch, blockSeq, blockHeads
			continue
		}
		if blockRows != rows || blockDim != dim || blockHidden != hidden || blockBatch != batch || blockSeq != seq || blockHeads != heads {
			return 0, 0, 0, 0, 0, 0, 0, false
		}
	}
	return rows, dim, hidden, batch, seq, heads, depth, true
}

func preNormTransformerStackF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormTransformerStack, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormTransformerStackAttrs)
	rows, dim, hidden, batch, seq, heads, depth, ok := preNormTransformerStackMetalGeometry(in, pa, false)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	inputPtrs := make([]C.uintptr_t, len(in))
	for i, value := range in {
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&value.Storage().F32()[0])))
	}
	out := tensor.New(tensor.F32, in[0].Shape())
	rc := C.mtl_prenorm_transformer_stack_f32(
		(*C.uintptr_t)(unsafe.Pointer(&inputPtrs[0])),
		C.uintptr_t(uintptr(unsafe.Pointer(&out.Storage().F32()[0]))),
		C.int(depth), C.int(rows), C.int(dim), C.int(hidden), C.int(batch), C.int(seq), C.int(heads),
		C.float(pa.Eps1), C.float(pa.Eps2),
	)
	runtime.KeepAlive(in)
	runtime.KeepAlive(out)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-transformer-stack failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func preNormTransformerStackBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPreNormTransformerStackBackward, in, attrs)
	}
	pa, _ := attrs.(backend.PreNormTransformerStackAttrs)
	rows, dim, hidden, batch, seq, heads, depth, ok := preNormTransformerStackMetalGeometry(in, pa, true)
	if !ok {
		return refFallback()
	}
	pa = pa.WithDefaults()
	inputPtrs := make([]C.uintptr_t, len(in))
	for i, value := range in {
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&value.Storage().F32()[0])))
	}
	out := make([]*tensor.Tensor, len(in)-1)
	outputPtrs := make([]C.uintptr_t, len(out))
	for i := range out {
		out[i] = tensor.New(tensor.F32, in[i].Shape())
		outputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&out[i].Storage().F32()[0])))
	}
	rc := C.mtl_prenorm_transformer_stack_backward_f32(
		(*C.uintptr_t)(unsafe.Pointer(&inputPtrs[0])),
		(*C.uintptr_t)(unsafe.Pointer(&outputPtrs[0])),
		C.int(depth), C.int(rows), C.int(dim), C.int(hidden), C.int(batch), C.int(seq), C.int(heads),
		C.float(pa.Eps1), C.float(pa.Eps2),
	)
	runtime.KeepAlive(in)
	runtime.KeepAlive(out)
	if rc != 0 {
		return nil, fmt.Errorf("metal: prenorm-transformer-stack-backward failed (code %d)", int(rc))
	}
	return out, nil
}

func layerNormSequenceClassifierMetalGeometry(in []*tensor.Tensor, attrs backend.LayerNormSequenceClassifierAttrs, backward bool) (rows, dim, classes, batch, seq int, ok bool) {
	want := 5
	if backward {
		want++
	}
	if len(in) != want {
		return 0, 0, 0, 0, 0, false
	}
	for _, value := range in {
		if value == nil || value.Dtype() != tensor.F32 || !value.IsContiguous() || value.Offset() != 0 || value.Numel() == 0 {
			return 0, 0, 0, 0, 0, false
		}
	}
	x, gamma, beta, weight, bias := in[0], in[1], in[2], in[3], in[4]
	attrs = attrs.WithDefaults()
	if x.Ndim() != 2 || attrs.Batch <= 0 {
		return 0, 0, 0, 0, 0, false
	}
	rows, dim, batch = x.Shape()[0], x.Shape()[1], attrs.Batch
	if rows <= 0 || dim <= 0 || rows%batch != 0 || gamma.Ndim() != 1 || gamma.Shape()[0] != dim ||
		beta.Ndim() != 1 || beta.Shape()[0] != dim || weight.Ndim() != 2 || weight.Shape()[0] != dim || weight.Shape()[1] <= 0 {
		return 0, 0, 0, 0, 0, false
	}
	classes, seq = weight.Shape()[1], rows/batch
	if bias.Ndim() != 1 || bias.Shape()[0] != classes {
		return 0, 0, 0, 0, 0, false
	}
	if backward && (in[5].Ndim() != 2 || !in[5].Shape().Equal(tensor.Shape{batch, classes})) {
		return 0, 0, 0, 0, 0, false
	}
	return rows, dim, classes, batch, seq, true
}

func layerNormSequenceClassifierF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpLayerNormSequenceClassifier, in, attrs)
	}
	pa, _ := attrs.(backend.LayerNormSequenceClassifierAttrs)
	rows, dim, classes, batch, seq, ok := layerNormSequenceClassifierMetalGeometry(in, pa, false)
	if !ok {
		return refFallback()
	}
	if layerNormSequenceClassifierHostPreferred(rows, dim, classes, batch, seq) {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := tensor.New(tensor.F32, tensor.Shape{batch, classes})
	rc := C.mtl_layernorm_sequence_classifier_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(classes), C.int(batch), C.int(seq), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: layernorm-sequence-classifier failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func layerNormSequenceClassifierBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpLayerNormSequenceClassifierBackward, in, attrs)
	}
	pa, _ := attrs.(backend.LayerNormSequenceClassifierAttrs)
	rows, dim, classes, batch, seq, ok := layerNormSequenceClassifierMetalGeometry(in, pa, true)
	if !ok {
		return refFallback()
	}
	if layerNormSequenceClassifierHostPreferred(rows, dim, classes, batch, seq) {
		return refFallback()
	}
	pa = pa.WithDefaults()
	out := []*tensor.Tensor{
		tensor.New(tensor.F32, in[0].Shape()),
		tensor.New(tensor.F32, in[1].Shape()),
		tensor.New(tensor.F32, in[2].Shape()),
		tensor.New(tensor.F32, in[3].Shape()),
		tensor.New(tensor.F32, in[4].Shape()),
	}
	rc := C.mtl_layernorm_sequence_classifier_backward_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&out[0].Storage().F32()[0]), (*C.float)(&out[1].Storage().F32()[0]),
		(*C.float)(&out[2].Storage().F32()[0]), (*C.float)(&out[3].Storage().F32()[0]),
		(*C.float)(&out[4].Storage().F32()[0]),
		C.int(rows), C.int(dim), C.int(classes), C.int(batch), C.int(seq), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: layernorm-sequence-classifier-backward failed (code %d)", int(rc))
	}
	return out, nil
}

// layerNormSequenceClassifierHostPreferred confines the measured synchronous
// host win to its exact M2 ViT geometry. The cached MPSGraph remains the safe
// route for every unmeasured shape.
func layerNormSequenceClassifierHostPreferred(rows, dim, classes, batch, seq int) bool {
	return runtime.GOARCH == "arm64" && rows == 520 && dim == 128 && classes == 10 && batch == 8 && seq == 65
}

func patchEmbedSequenceMetalGeometry(in []*tensor.Tensor, attrs backend.PatchEmbedSequenceAttrs, backward bool) (rows, patchDim, dim, batch, patches, seq int, ok bool) {
	want := 5
	if backward {
		want++
	}
	if len(in) != want {
		return 0, 0, 0, 0, 0, 0, false
	}
	for _, value := range in {
		if value == nil || value.Dtype() != tensor.F32 || !value.IsContiguous() || value.Offset() != 0 || value.Numel() == 0 {
			return 0, 0, 0, 0, 0, 0, false
		}
	}
	patchRows, class, pos, weight, bias := in[0], in[1], in[2], in[3], in[4]
	attrs = attrs.WithDefaults()
	if patchRows.Ndim() != 2 || class.Ndim() != 2 || pos.Ndim() != 2 || weight.Ndim() != 2 || bias.Ndim() != 1 || attrs.Batch <= 0 {
		return 0, 0, 0, 0, 0, 0, false
	}
	rows, patchDim, batch = patchRows.Shape()[0], patchRows.Shape()[1], attrs.Batch
	dim = weight.Shape()[1]
	if rows <= 0 || rows%batch != 0 || patchDim <= 0 || dim <= 0 || weight.Shape()[0] != patchDim ||
		!class.Shape().Equal(tensor.Shape{1, dim}) || bias.Shape()[0] != dim {
		return 0, 0, 0, 0, 0, 0, false
	}
	patches, seq = rows/batch, rows/batch+1
	if !pos.Shape().Equal(tensor.Shape{seq, dim}) {
		return 0, 0, 0, 0, 0, 0, false
	}
	if backward && !in[5].Shape().Equal(tensor.Shape{batch * seq, dim}) {
		return 0, 0, 0, 0, 0, 0, false
	}
	return rows, patchDim, dim, batch, patches, seq, true
}

func patchEmbedSequenceF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPatchEmbedSequence, in, attrs)
	}
	pa, _ := attrs.(backend.PatchEmbedSequenceAttrs)
	rows, patchDim, dim, batch, patches, seq, ok := patchEmbedSequenceMetalGeometry(in, pa, false)
	if !ok {
		return refFallback()
	}
	out := tensor.New(tensor.F32, tensor.Shape{batch * seq, dim})
	rc := C.mtl_patch_embed_sequence_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(patchDim), C.int(dim), C.int(batch), C.int(patches), C.int(seq),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: patch-embed-sequence failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func patchEmbedSequenceBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpPatchEmbedSequenceBackward, in, attrs)
	}
	pa, _ := attrs.(backend.PatchEmbedSequenceAttrs)
	rows, patchDim, dim, batch, patches, seq, ok := patchEmbedSequenceMetalGeometry(in, pa, true)
	if !ok {
		return refFallback()
	}
	out := make([]*tensor.Tensor, 5)
	for i := range out {
		out[i] = tensor.New(tensor.F32, in[i].Shape())
	}
	rc := C.mtl_patch_embed_sequence_backward_f32(
		(*C.float)(&in[0].Storage().F32()[0]), (*C.float)(&in[1].Storage().F32()[0]),
		(*C.float)(&in[2].Storage().F32()[0]), (*C.float)(&in[3].Storage().F32()[0]),
		(*C.float)(&in[4].Storage().F32()[0]), (*C.float)(&in[5].Storage().F32()[0]),
		(*C.float)(&out[0].Storage().F32()[0]), (*C.float)(&out[1].Storage().F32()[0]),
		(*C.float)(&out[2].Storage().F32()[0]), (*C.float)(&out[3].Storage().F32()[0]),
		(*C.float)(&out[4].Storage().F32()[0]),
		C.int(rows), C.int(patchDim), C.int(dim), C.int(batch), C.int(patches), C.int(seq),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: patch-embed-sequence-backward failed (code %d)", int(rc))
	}
	return out, nil
}

// ViTLossAndGradF32 implements vision's optional whole-objective capability.
// Invalid or unsupported geometry returns supported=false so the caller can
// preserve portable tape semantics without coupling vision to this package.
func (Backend) ViTLossAndGradF32(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) (
	*tensor.Tensor, []*tensor.Tensor, bool, error) {
	if !vitLossAndGradMetalGeometry(in, attrs) {
		return nil, nil, false, nil
	}
	params := in[2:]
	loss := tensor.New(tensor.F32, tensor.Shape{})
	grads := make([]*tensor.Tensor, len(params))
	inputPtrs := make([]C.uintptr_t, len(in))
	outputPtrs := make([]C.uintptr_t, 1+len(params))
	for i, value := range in {
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&value.Storage().F32()[0])))
	}
	outputPtrs[0] = C.uintptr_t(uintptr(unsafe.Pointer(&loss.Storage().F32()[0])))
	for i, parameter := range params {
		//perfscan:ignore PS2001 one owned result tensor is required per parameter gradient
		grads[i] = tensor.New(tensor.F32, parameter.Shape())
		outputPtrs[i+1] = C.uintptr_t(uintptr(unsafe.Pointer(&grads[i].Storage().F32()[0])))
	}
	rc := C.mtl_vit_loss_and_grad_f32(
		(*C.uintptr_t)(unsafe.Pointer(&inputPtrs[0])),
		(*C.uintptr_t)(unsafe.Pointer(&outputPtrs[0])),
		C.int(attrs.Depth), C.int(attrs.Batch), C.int(attrs.Patches), C.int(attrs.PatchDim),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads), C.int(attrs.Classes),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps),
	)
	runtime.KeepAlive(in)
	runtime.KeepAlive(loss)
	runtime.KeepAlive(grads)
	if rc != 0 {
		return nil, nil, true, fmt.Errorf("metal: ViT loss-and-gradient failed (code %d)", int(rc))
	}
	return loss, grads, true, nil
}

// ViTForwardF32 evaluates the classifier portion of the cached ViT graph.
func (Backend) ViTForwardF32(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) (*tensor.Tensor, bool, error) {
	if len(in) < 2 || in[1] != nil || !vitMetalGraphGeometry(in, attrs) {
		return nil, false, nil
	}
	out := tensor.New(tensor.F32, tensor.Shape{attrs.Batch, attrs.Classes})
	inputPtrs := make([]C.uintptr_t, len(in))
	var pins runtime.Pinner
	defer pins.Unpin()
	for i, value := range in {
		if value == nil {
			continue
		}
		data := &value.Storage().F32()[0]
		pins.Pin(data)
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
	}
	data := &out.Storage().F32()[0]
	pins.Pin(data)
	output := C.uintptr_t(uintptr(unsafe.Pointer(data)))
	rc := C.mtl_vit_forward_f32(
		&inputPtrs[0], output,
		C.int(attrs.Depth), C.int(attrs.Batch), C.int(attrs.Patches), C.int(attrs.PatchDim),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads), C.int(attrs.Classes),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps),
	)
	if rc != 0 {
		return nil, true, fmt.Errorf("metal: ViT forward failed (code %d)", int(rc))
	}
	return out, true, nil
}

func vitLossAndGradMetalGeometry(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) bool {
	return len(in) >= 2 && in[1] != nil && vitMetalGraphGeometry(in, attrs)
}

func vitMetalGraphGeometry(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) bool {
	maxDepth := 8
	if len(in) >= 2 && in[1] == nil {
		maxDepth = 12
	}
	if attrs.Depth < 1 || attrs.Depth > maxDepth || attrs.Batch <= 0 || attrs.Patches <= 0 ||
		attrs.PatchDim <= 0 || attrs.Dim <= 0 || attrs.Hidden <= 0 || attrs.Heads <= 0 ||
		attrs.Classes <= 0 || attrs.Dim%attrs.Heads != 0 || attrs.Eps1 <= 0 ||
		attrs.Eps2 <= 0 || attrs.FinalEps <= 0 || math.IsInf(attrs.Eps1, 0) ||
		math.IsInf(attrs.Eps2, 0) || math.IsInf(attrs.FinalEps, 0) || len(in) != 10+12*attrs.Depth {
		return false
	}
	for i, value := range in {
		if i == 1 && value == nil {
			continue
		}
		if value == nil || value.Dtype() != tensor.F32 || !value.IsContiguous() ||
			value.Offset() != 0 || value.Numel() == 0 {
			return false
		}
	}
	if !vitMetalShape2(in[0], attrs.Batch*attrs.Patches, attrs.PatchDim) {
		return false
	}
	if targets := in[1]; targets != nil {
		if !vitMetalShape1(targets, attrs.Batch) {
			return false
		}
		for _, target := range targets.Storage().F32() {
			class := int(target)
			if target != float32(class) || class < 0 || class >= attrs.Classes {
				return false
			}
		}
	}
	params := in[2:]
	seq := attrs.Patches + 1
	if !vitMetalShape2(params[0], 1, attrs.Dim) || !vitMetalShape2(params[1], seq, attrs.Dim) ||
		!vitMetalShape2(params[2], attrs.PatchDim, attrs.Dim) || !vitMetalShape1(params[3], attrs.Dim) {
		return false
	}
	for block := 0; block < attrs.Depth; block++ {
		p := 4 + 12*block
		if !vitMetalShape1(params[p], attrs.Dim) || !vitMetalShape1(params[p+1], attrs.Dim) ||
			!vitMetalShape2(params[p+2], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+3], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+4], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+5], attrs.Dim, attrs.Dim) ||
			!vitMetalShape1(params[p+6], attrs.Dim) || !vitMetalShape1(params[p+7], attrs.Dim) ||
			!vitMetalShape2(params[p+8], attrs.Dim, attrs.Hidden) ||
			!vitMetalShape1(params[p+9], attrs.Hidden) ||
			!vitMetalShape2(params[p+10], attrs.Hidden, attrs.Dim) ||
			!vitMetalShape1(params[p+11], attrs.Dim) {
			return false
		}
	}
	final := 4 + 12*attrs.Depth
	return vitMetalShape1(params[final], attrs.Dim) && vitMetalShape1(params[final+1], attrs.Dim) &&
		vitMetalShape2(params[final+2], attrs.Dim, attrs.Classes) && vitMetalShape1(params[final+3], attrs.Classes)
}

func vitMetalShape1(value *tensor.Tensor, n int) bool {
	return value.Ndim() == 1 && value.Shape()[0] == n
}

func vitMetalShape2(value *tensor.Tensor, rows, cols int) bool {
	return value.Ndim() == 2 && value.Shape()[0] == rows && value.Shape()[1] == cols
}

type vitAdamWMetalSession struct {
	mu     sync.Mutex
	handle C.uintptr_t
	attrs  backend.ViTLossAndGradAttrs
	shapes []tensor.Shape
	closed bool
}

// NewViTAdamWSessionF32 implements vision's optional resident training-session
// capability. Valid Metal geometries retain their parameters and optimizer
// state in native buffers; unsupported geometries ask vision to use its
// portable F32 AdamW implementation.
func (Backend) NewViTAdamWSessionF32(
	params []*tensor.Tensor,
	attrs backend.ViTLossAndGradAttrs,
	optim backend.AdamWAttrs,
) (backend.AdamWSession, bool, error) {
	dummy := []*tensor.Tensor{
		tensor.New(tensor.F32, tensor.Shape{attrs.Batch * attrs.Patches, attrs.PatchDim}),
		tensor.New(tensor.F32, tensor.Shape{attrs.Batch}),
	}
	dummy = append(dummy, params...)
	if !vitLossAndGradMetalGeometry(dummy, attrs) {
		return nil, false, nil
	}
	if !validMetalAdamWAttrs(optim) {
		return nil, true, fmt.Errorf("metal: invalid ViT AdamW configuration")
	}
	paramPtrs := make([]C.uintptr_t, len(params))
	shapes := make([]tensor.Shape, len(params))
	for i, parameter := range params {
		paramPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&parameter.Storage().F32()[0])))
		shapes[i] = parameter.Shape().Clone()
	}
	var status C.int
	handle := C.mtl_vit_adamw_session_new(
		(*C.uintptr_t)(unsafe.Pointer(&paramPtrs[0])),
		C.int(attrs.Depth), C.int(attrs.Batch), C.int(attrs.Patches), C.int(attrs.PatchDim),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads), C.int(attrs.Classes),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps),
		C.float(optim.LR), C.float(optim.Beta1), C.float(optim.Beta2),
		C.float(optim.Eps), C.float(optim.WeightDecay), &status,
	)
	runtime.KeepAlive(params)
	if handle == 0 || status != 0 {
		return nil, true, fmt.Errorf("metal: ViT AdamW session construction failed (code %d)", int(status))
	}
	return &vitAdamWMetalSession{handle: handle, attrs: attrs, shapes: shapes}, true, nil
}

func (s *vitAdamWMetalSession) Step(patches, targets *tensor.Tensor) (*tensor.Tensor, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("metal: ViT AdamW session is closed")
	}
	if patches == nil || targets == nil || patches.Dtype() != tensor.F32 || targets.Dtype() != tensor.F32 ||
		!patches.IsContiguous() || !targets.IsContiguous() || patches.Offset() != 0 || targets.Offset() != 0 ||
		!patches.Shape().Equal(tensor.Shape{s.attrs.Batch * s.attrs.Patches, s.attrs.PatchDim}) ||
		!targets.Shape().Equal(tensor.Shape{s.attrs.Batch}) {
		return nil, fmt.Errorf("metal: ViT AdamW step needs contiguous offset-zero F32 patches [%d,%d] and targets [%d]",
			s.attrs.Batch*s.attrs.Patches, s.attrs.PatchDim, s.attrs.Batch)
	}
	for _, value := range targets.Storage().F32() {
		class := int(value)
		if value != float32(class) || class < 0 || class >= s.attrs.Classes {
			return nil, fmt.Errorf("metal: ViT AdamW target %v outside classes %d", value, s.attrs.Classes)
		}
	}
	loss := tensor.New(tensor.F32, tensor.Shape{})
	rc := C.mtl_vit_adamw_session_step(
		s.handle,
		(*C.float)(&patches.Storage().F32()[0]),
		(*C.float)(&targets.Storage().F32()[0]),
		(*C.float)(&loss.Storage().F32()[0]),
	)
	runtime.KeepAlive(patches)
	runtime.KeepAlive(targets)
	runtime.KeepAlive(loss)
	if rc != 0 {
		return nil, fmt.Errorf("metal: ViT AdamW step failed (code %d)", int(rc))
	}
	return loss, nil
}

func (s *vitAdamWMetalSession) Sync(params []*tensor.Tensor) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("metal: ViT AdamW session is closed")
	}
	if len(params) != len(s.shapes) {
		return fmt.Errorf("metal: ViT AdamW sync got %d parameters, want %d", len(params), len(s.shapes))
	}
	paramPtrs := make([]C.uintptr_t, len(params))
	for i, parameter := range params {
		if parameter == nil || parameter.Dtype() != tensor.F32 || !parameter.IsContiguous() || parameter.Offset() != 0 ||
			!parameter.Shape().Equal(s.shapes[i]) {
			return fmt.Errorf("metal: ViT AdamW sync parameter %d does not match its construction tensor", i)
		}
		paramPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&parameter.Storage().F32()[0])))
	}
	rc := C.mtl_vit_adamw_session_sync(s.handle, (*C.uintptr_t)(unsafe.Pointer(&paramPtrs[0])))
	runtime.KeepAlive(params)
	if rc != 0 {
		return fmt.Errorf("metal: ViT AdamW sync failed (code %d)", int(rc))
	}
	return nil
}

func (s *vitAdamWMetalSession) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	rc := C.mtl_vit_adamw_session_close(s.handle)
	s.handle = 0
	if rc != 0 {
		return fmt.Errorf("metal: ViT AdamW close failed (code %d)", int(rc))
	}
	return nil
}

func validMetalAdamWAttrs(optim backend.AdamWAttrs) bool {
	finite := func(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }
	return finite(optim.LR) && optim.LR > 0 && finite(optim.Beta1) && optim.Beta1 >= 0 && optim.Beta1 < 1 &&
		finite(optim.Beta2) && optim.Beta2 >= 0 && optim.Beta2 < 1 && finite(optim.Eps) && optim.Eps > 0 &&
		finite(optim.WeightDecay) && optim.WeightDecay >= 0
}

// GPTLossAndGradF32 implements nlp's optional whole-objective capability.
// Invalid or unsupported geometry returns supported=false so the caller can
// preserve portable tape semantics without coupling nlp to this package.
func (Backend) GPTLossAndGradF32(in []*tensor.Tensor, attrs backend.GPTLossAndGradAttrs) (
	*tensor.Tensor, []*tensor.Tensor, bool, error) {
	if !gptLossAndGradMetalGeometry(in, attrs) {
		return nil, nil, false, nil
	}
	params := in[2:]
	loss := tensor.New(tensor.F32, tensor.Shape{})
	grads := make([]*tensor.Tensor, len(params))
	inputPtrs := make([]C.uintptr_t, len(in))
	outputPtrs := make([]C.uintptr_t, 1+len(params))
	// The native call can copy these numeric buffers on GCD workers.
	// Keep the backing storage pinned until every copy and GPU command completes.
	var pins runtime.Pinner
	defer pins.Unpin()
	for i, value := range in {
		data := &value.Storage().F32()[0]
		pins.Pin(data)
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
	}
	lossData := &loss.Storage().F32()[0]
	pins.Pin(lossData)
	outputPtrs[0] = C.uintptr_t(uintptr(unsafe.Pointer(lossData)))
	for i, parameter := range params {
		//perfscan:ignore PS2001 one owned result tensor is required per parameter gradient
		grads[i] = tensor.New(tensor.F32, parameter.Shape())
		data := &grads[i].Storage().F32()[0]
		pins.Pin(data)
		outputPtrs[i+1] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
	}
	rc := C.mtl_gpt_loss_and_grad_f32(
		(*C.uintptr_t)(unsafe.Pointer(&inputPtrs[0])),
		(*C.uintptr_t)(unsafe.Pointer(&outputPtrs[0])),
		C.int(attrs.Depth), C.int(attrs.Seq), C.int(attrs.Ctx), C.int(attrs.Vocab),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps),
	)
	runtime.KeepAlive(in)
	runtime.KeepAlive(loss)
	runtime.KeepAlive(grads)
	if rc != 0 {
		return nil, nil, true, fmt.Errorf("metal: GPT loss-and-gradient failed (code %d)", int(rc))
	}
	return loss, grads, true, nil
}

type gptAdamWMetalSession struct {
	mu     sync.Mutex
	handle C.uintptr_t
	attrs  backend.GPTLossAndGradAttrs
	shapes []tensor.Shape
	closed bool
}

// NewGPTAdamWSessionF32 implements nlp's optional resident training-session
// capability. Valid Metal geometries retain their parameters and optimizer
// state in native buffers; unsupported geometries ask nlp to use its portable
// F32 AdamW implementation.
func (Backend) NewGPTAdamWSessionF32(
	params []*tensor.Tensor,
	attrs backend.GPTLossAndGradAttrs,
	optim backend.AdamWAttrs,
) (backend.AdamWSession, bool, error) {
	dummy := []*tensor.Tensor{
		tensor.New(tensor.F32, tensor.Shape{attrs.Seq}),
		tensor.New(tensor.F32, tensor.Shape{attrs.Seq}),
	}
	dummy = append(dummy, params...)
	if !gptLossAndGradMetalGeometry(dummy, attrs) {
		return nil, false, nil
	}
	if !validMetalAdamWAttrs(optim) {
		return nil, true, fmt.Errorf("metal: invalid GPT AdamW configuration")
	}
	paramPtrs := make([]C.uintptr_t, len(params))
	shapes := make([]tensor.Shape, len(params))
	for i, parameter := range params {
		paramPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&parameter.Storage().F32()[0])))
		shapes[i] = parameter.Shape().Clone()
	}
	var status C.int
	handle := C.mtl_gpt_adamw_session_new(
		(*C.uintptr_t)(unsafe.Pointer(&paramPtrs[0])),
		C.int(attrs.Depth), C.int(attrs.Seq), C.int(attrs.Ctx), C.int(attrs.Vocab),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps),
		C.float(optim.LR), C.float(optim.Beta1), C.float(optim.Beta2),
		C.float(optim.Eps), C.float(optim.WeightDecay), &status,
	)
	runtime.KeepAlive(params)
	if handle == 0 || status != 0 {
		return nil, true, fmt.Errorf("metal: GPT AdamW session construction failed (code %d)", int(status))
	}
	return &gptAdamWMetalSession{handle: handle, attrs: attrs, shapes: shapes}, true, nil
}

func (s *gptAdamWMetalSession) Step(tokenIndices, targets *tensor.Tensor) (*tensor.Tensor, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("metal: GPT AdamW session is closed")
	}
	if tokenIndices == nil || targets == nil || tokenIndices.Dtype() != tensor.F32 || targets.Dtype() != tensor.F32 ||
		!tokenIndices.IsContiguous() || !targets.IsContiguous() || tokenIndices.Offset() != 0 || targets.Offset() != 0 ||
		!tokenIndices.Shape().Equal(tensor.Shape{s.attrs.Seq}) || !targets.Shape().Equal(tensor.Shape{s.attrs.Seq}) {
		return nil, fmt.Errorf("metal: GPT AdamW step needs contiguous offset-zero F32 token and target vectors of length %d", s.attrs.Seq)
	}
	loss := tensor.New(tensor.F32, tensor.Shape{})
	rc := C.mtl_gpt_adamw_session_step(
		s.handle,
		(*C.float)(&tokenIndices.Storage().F32()[0]),
		(*C.float)(&targets.Storage().F32()[0]),
		(*C.float)(&loss.Storage().F32()[0]),
	)
	runtime.KeepAlive(tokenIndices)
	runtime.KeepAlive(targets)
	runtime.KeepAlive(loss)
	if rc != 0 {
		return nil, fmt.Errorf("metal: GPT AdamW step failed (code %d)", int(rc))
	}
	return loss, nil
}

func (s *gptAdamWMetalSession) Sync(params []*tensor.Tensor) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("metal: GPT AdamW session is closed")
	}
	if len(params) != len(s.shapes) {
		return fmt.Errorf("metal: GPT AdamW sync got %d parameters, want %d", len(params), len(s.shapes))
	}
	paramPtrs := make([]C.uintptr_t, len(params))
	for i, parameter := range params {
		if parameter == nil || parameter.Dtype() != tensor.F32 || !parameter.IsContiguous() || parameter.Offset() != 0 ||
			!parameter.Shape().Equal(s.shapes[i]) {
			return fmt.Errorf("metal: GPT AdamW sync parameter %d does not match its construction tensor", i)
		}
		paramPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(&parameter.Storage().F32()[0])))
	}
	rc := C.mtl_gpt_adamw_session_sync(s.handle, (*C.uintptr_t)(unsafe.Pointer(&paramPtrs[0])))
	runtime.KeepAlive(params)
	if rc != 0 {
		return fmt.Errorf("metal: GPT AdamW sync failed (code %d)", int(rc))
	}
	return nil
}

func (s *gptAdamWMetalSession) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	rc := C.mtl_gpt_adamw_session_close(s.handle)
	s.handle = 0
	if rc != 0 {
		return fmt.Errorf("metal: GPT AdamW close failed (code %d)", int(rc))
	}
	return nil
}

func gptLossAndGradMetalGeometry(in []*tensor.Tensor, attrs backend.GPTLossAndGradAttrs) bool {
	if attrs.Depth < 1 || attrs.Depth > 8 || attrs.Seq <= 0 || attrs.Ctx < attrs.Seq ||
		attrs.Vocab <= 0 || attrs.Dim <= 0 || attrs.Hidden <= 0 || attrs.Heads <= 0 ||
		attrs.Dim%attrs.Heads != 0 || attrs.Eps1 <= 0 || attrs.Eps2 <= 0 ||
		attrs.FinalEps <= 0 || math.IsInf(attrs.Eps1, 0) || math.IsInf(attrs.Eps2, 0) ||
		math.IsInf(attrs.FinalEps, 0) || len(in) != 7+12*attrs.Depth {
		return false
	}
	for _, value := range in {
		if value == nil || value.Dtype() != tensor.F32 || !value.IsContiguous() ||
			value.Offset() != 0 || value.Numel() == 0 {
			return false
		}
	}
	if !vitMetalShape1(in[0], attrs.Seq) || !vitMetalShape1(in[1], attrs.Seq) {
		return false
	}
	for _, value := range in[0].Storage().F32() {
		token := int(value)
		if value != float32(token) || token < 0 || token >= attrs.Vocab {
			return false
		}
	}
	for _, value := range in[1].Storage().F32() {
		target := int(value)
		if value != float32(target) || target < 0 || target >= attrs.Vocab {
			return false
		}
	}
	params := in[2:]
	if !vitMetalShape2(params[0], attrs.Vocab, attrs.Dim) ||
		!vitMetalShape2(params[1], attrs.Ctx, attrs.Dim) {
		return false
	}
	for block := 0; block < attrs.Depth; block++ {
		p := 2 + 12*block
		if !vitMetalShape1(params[p], attrs.Dim) || !vitMetalShape1(params[p+1], attrs.Dim) ||
			!vitMetalShape2(params[p+2], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+3], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+4], attrs.Dim, attrs.Dim) ||
			!vitMetalShape2(params[p+5], attrs.Dim, attrs.Dim) ||
			!vitMetalShape1(params[p+6], attrs.Dim) || !vitMetalShape1(params[p+7], attrs.Dim) ||
			!vitMetalShape2(params[p+8], attrs.Dim, attrs.Hidden) ||
			!vitMetalShape1(params[p+9], attrs.Hidden) ||
			!vitMetalShape2(params[p+10], attrs.Hidden, attrs.Dim) ||
			!vitMetalShape1(params[p+11], attrs.Dim) {
			return false
		}
	}
	final := 2 + 12*attrs.Depth
	return vitMetalShape1(params[final], attrs.Dim) &&
		vitMetalShape1(params[final+1], attrs.Dim) &&
		vitMetalShape2(params[final+2], attrs.Dim, attrs.Vocab)
}

// rmsnormBackwardF32 computes the RMSNorm gradient on the GPU (§R29/§R35): (x,gamma,g) →
// (dx, dgamma), one Metal thread per row (dx per-row, dgamma via float atomics). It makes
// RMSNorm TRAINING run on the GPU. f32-only; empty tensors fall back to the reference (§I4).
func rmsnormBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpRMSNormBackward, in, attrs)
	}
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: rmsnorm-backward wants (x, gamma, g), got %d inputs", len(in))
	}
	x, gamma, g := in[0], in[1], in[2]
	if x.Dtype() != tensor.F32 || gamma.Dtype() != tensor.F32 || g.Dtype() != tensor.F32 || x.Ndim() < 1 {
		return refFallback()
	}
	d := x.Shape()[x.Ndim()-1]
	if gamma.Ndim() != 1 || gamma.Shape()[0] != d || !g.Shape().Equal(x.Shape()) {
		return nil, fmt.Errorf("metal: rmsnorm-backward gamma [%d]/g %v mismatch x %v", d, g.Shape(), x.Shape())
	}
	rows := 0
	if d > 0 {
		rows = x.Numel() / d
	}
	if rows == 0 || d == 0 {
		return refFallback()
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	xc, gc, gupc := x.Contiguous(), gamma.Contiguous(), g.Contiguous()
	dx := tensor.New(tensor.F32, x.Shape())
	dgamma := tensor.New(tensor.F32, gamma.Shape()) // zero-initialized: atomic accumulator
	rc := C.mtl_rmsnorm_backward_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&gupc.Storage().F32()[0]),
		(*C.float)(&dx.Storage().F32()[0]),
		(*C.float)(&dgamma.Storage().F32()[0]),
		C.int(rows), C.int(d), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: rmsnorm-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dx, dgamma}, nil
}

// rmsnormF32 computes RMSNorm on the GPU (§R29): y = x/√(mean(x²)+eps)·γ over the last
// axis, one Metal thread per row. Inputs (x[...,d], gamma[d]); f32-only, falling back to
// the reference (§I4) for empty tensors. Keeps activations on the GPU between matmuls in
// an LLM forward pass instead of bouncing norms through the CPU.
func rmsnormF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpRMSNorm, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: rmsnorm wants (x, gamma), got %d inputs", len(in))
	}
	x, gamma := in[0], in[1]
	if x.Dtype() != tensor.F32 || gamma.Dtype() != tensor.F32 || x.Ndim() < 1 {
		return refFallback()
	}
	d := x.Shape()[x.Ndim()-1]
	if gamma.Ndim() != 1 || gamma.Shape()[0] != d {
		return nil, fmt.Errorf("metal: rmsnorm gamma must be [%d], got %v", d, gamma.Shape())
	}
	rows := 0
	if d > 0 {
		rows = x.Numel() / d
	}
	if rows == 0 || d == 0 {
		return refFallback() // nothing to launch
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	xc, gc := x.Contiguous(), gamma.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_rmsnorm_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(d), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: rmsnorm failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// ropeKernelF32 returns the GPU kernel for RoPE forward (op=OpRoPE) or its backward
// (op=OpRoPEBackward, the inverse rotation) on the split-half rule (§R28/§R92). Both take
// one rank-2 tensor (q or the upstream gradient g); the per-head inverse frequencies
// (PI/YaRN folded in) and position divisor are precomputed on the host by backend.RoPEFreqs,
// so the forward keeps Q/K resident before attention and the backward keeps the gradient
// resident during backprop. f32-only; the xPos variant (§R125) and empty tensors fall back
// to the reference (§I4).
func ropeKernelF32(op backend.Op, backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		refFallback := func() ([]*tensor.Tensor, error) {
			return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), op, in, attrs)
		}
		if len(in) != 1 {
			return nil, fmt.Errorf("metal: rope wants 1 input, got %d", len(in))
		}
		q := in[0]
		pr, _ := attrs.(backend.RoPEAttrs)
		if q.Dtype() != tensor.F32 || q.Ndim() != 2 || pr.XPos {
			return refFallback()
		}
		seq, width := q.Shape()[0], q.Shape()[1]
		heads := pr.Heads
		if heads <= 0 {
			heads = 1
		}
		if width%heads != 0 {
			return nil, fmt.Errorf("metal: rope width %d not divisible by heads %d", width, heads)
		}
		hd := width / heads
		if hd%2 != 0 {
			return nil, fmt.Errorf("metal: rope head dim %d must be even", hd)
		}
		half := hd / 2
		if seq == 0 || width == 0 {
			return refFallback()
		}
		inv, posDiv := backend.RoPEFreqs(hd, pr)
		invF32 := make([]float32, half)
		for i := range invF32 {
			invF32[i] = float32(inv[i])
		}
		qc := q.Contiguous()
		out := tensor.New(tensor.F32, q.Shape())
		xp := (*C.float)(&qc.Storage().F32()[0])
		ip := (*C.float)(&invF32[0])
		outp := (*C.float)(&out.Storage().F32()[0])
		var rc C.int
		if backward {
			rc = C.mtl_rope_backward_f32(xp, ip, outp,
				C.int(seq), C.int(width), C.int(heads), C.int(hd), C.int(half), C.int(pr.PosOffset), C.float(posDiv))
		} else {
			rc = C.mtl_rope_f32(xp, ip, outp,
				C.int(seq), C.int(width), C.int(heads), C.int(hd), C.int(half), C.int(pr.PosOffset), C.float(posDiv))
		}
		if rc != 0 {
			return nil, fmt.Errorf("metal: rope failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
}

// embedBackwardF32 computes dtable[idx[i],:] += g[i,:] directly in host memory. GoAI tensors
// are host-resident at this boundary: the former Metal path uploaded idx, g, and a zeroed full
// table, submitted and synchronized an atomic kernel, then downloaded the full table before
// returning. A typed host scatter performs strictly less movement, avoids atomics, and is
// deterministic while preserving the reference backend's per-add f32 rounding exactly.
// Empty/non-f32 inputs still use the reference fallback (§I4).
func embedBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpEmbedBackward, in, attrs)
	}
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: embed-backward wants (table, idx, g), got %d inputs", len(in))
	}
	table, idx, g := in[0], in[1], in[2]
	if table.Ndim() != 2 || idx.Ndim() != 1 || g.Dtype() != tensor.F32 {
		return refFallback()
	}
	n, d := table.Shape()[0], table.Shape()[1]
	m := idx.Shape()[0]
	if !g.Shape().Equal(tensor.Shape{m, d}) {
		return nil, fmt.Errorf("metal: embed-backward g must be [%d,%d], got %v", m, d, g.Shape())
	}
	if m == 0 || d == 0 || n == 0 {
		return refFallback()
	}
	gc := g.Contiguous()
	dtable := tensor.New(tensor.F32, table.Shape())
	ds := dtable.Storage().F32()
	gs := gc.Storage().F32()
	for i := range m {
		t := int(idx.AtF64(i))
		if t < 0 || t >= n {
			return nil, fmt.Errorf("metal: embed-backward index %d out of range [0,%d)", t, n)
		}
		drow := ds[t*d : t*d+d]
		grow := gs[i*d : i*d+d]
		for j, gv := range grow {
			drow[j] = float32(float64(drow[j]) + float64(gv))
		}
	}
	return []*tensor.Tensor{dtable}, nil
}

// benchmarkEmbedBackwardMetalF32 preserves the pre-change upload → atomic Metal scatter →
// download implementation as a mutation-proven benchmark control. Production dispatch never
// calls this function; keeping the control in this cgo translation unit lets benchmarks compare
// both arms in one binary without build-reverting the candidate under measurement.
func benchmarkEmbedBackwardMetalF32(in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	table, idx, g := in[0], in[1], in[2]
	n, d := table.Shape()[0], table.Shape()[1]
	m := idx.Shape()[0]
	idxF := make([]float32, m)
	for i := range idxF {
		t := int(idx.AtF64(i))
		if t < 0 || t >= n {
			return nil, fmt.Errorf("metal: embed-backward control index %d out of range [0,%d)", t, n)
		}
		idxF[i] = float32(t)
	}
	gc := g.Contiguous()
	dtable := tensor.New(tensor.F32, table.Shape())
	rc := C.mtl_embed_backward_f32(
		(*C.float)(&idxF[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&dtable.Storage().F32()[0]),
		C.int(n), C.int(d), C.int(m),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: embed-backward control failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dtable}, nil
}

// crossentropyBackwardF32 computes the cross-entropy gradient on the GPU (ADR-0007), one
// Metal thread per row: dz = gv·(softmax(z) − q')/b (+z-loss). It makes the loss gradient
// (which seeds the whole backward pass) run on the GPU. Logits z must be f32; targets are
// read via AtF64 into an f32 buffer (any dtype). Empty/non-f32 z → ref (§I4).
// embedF32 is the token-embedding row gather (§T402, host-side since §T410): out[i,:] =
// table[idx[i],:]. §T410's real-workload op profile caught the original GPU version REGRESSING —
// a gather is tiny and memory-bound, and uploading the whole [vocab,dim] table per call (~2.5ms at
// 4096×512) cost more than the entire gather; the old ref fallback (~1ms) was faster. A direct f32
// host copy (~50µs) beats both — no cgo, and no staleness risk when training mutates the table.
func embedF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpEmbed, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: embed wants (table, idx), got %d inputs", len(in))
	}
	table, idx := in[0], in[1]
	if table.Dtype() != tensor.F32 || table.Ndim() != 2 || idx.Ndim() != 1 {
		return refFallback()
	}
	n, d := table.Shape()[0], table.Shape()[1]
	m := idx.Shape()[0]
	if n == 0 || d == 0 || m == 0 {
		return refFallback()
	}
	ts := table.Contiguous().Storage().F32()
	out := tensor.New(tensor.F32, tensor.Shape{m, d})
	os := out.Storage().F32()
	for i := 0; i < m; i++ {
		r := int(idx.AtF64(i))
		if r < 0 || r >= n {
			return nil, fmt.Errorf("metal: embed index %d out of range [0,%d)", r, n)
		}
		copy(os[i*d:(i+1)*d], ts[r*d:(r+1)*d])
	}
	return []*tensor.Tensor{out}, nil
}

// crossentropyF32 is the fused cross-entropy FORWARD on the GPU (§T401): per row lse−z[target],
// meaned over the batch. Basic case only (label_smoothing=0, z_loss=0) — the smoothed/z-loss forms
// fall back to the reference (§I4). §T401 measured the CPU-fallback forward at ~20ms (~2/3 of the
// GPT forward); this cooperative kernel (one 256-thread threadgroup per [seq,vocab] row) replaces it.
func crossentropyF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpCrossEntropy, in, attrs)
	}
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: crossentropy wants (logits, targets), got %d inputs", len(in))
	}
	z, tg := in[0], in[1]
	if z.Dtype() != tensor.F32 || z.Ndim() != 2 || tg.Ndim() != 1 {
		return refFallback()
	}
	pa, _ := attrs.(backend.CrossEntropyAttrs)
	if !pa.IsBasic() {
		return refFallback() // smoothed / z-loss / masked / non-mean forms stay on the reference
	}
	b, c := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != b {
		return nil, fmt.Errorf("metal: crossentropy targets len %d != batch %d", tg.Shape()[0], b)
	}
	if b == 0 || c == 0 {
		return refFallback()
	}
	tf := make([]float32, b)
	for i := range tf {
		ti := int(tg.AtF64(i))
		if ti < 0 || ti >= c {
			return nil, fmt.Errorf("metal: crossentropy target %d out of range [0,%d)", ti, c)
		}
		tf[i] = float32(ti)
	}
	zc := z.Contiguous()
	losses := make([]float32, b)
	rc := C.mtl_crossentropy_f32(
		(*C.float)(&zc.Storage().F32()[0]),
		(*C.float)(&tf[0]),
		(*C.float)(&losses[0]),
		C.int(b), C.int(c),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: crossentropy failed (code %d)", int(rc))
	}
	var total float64
	for _, l := range losses {
		total += float64(l)
	}
	out := tensor.NewOn(ctx.Device(), z.Dtype(), tensor.Shape{})
	out.SetF64(total / float64(b))
	return []*tensor.Tensor{out}, nil
}

func crossentropyBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpCrossEntropyBackward, in, attrs)
	}
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: crossentropy-backward wants (z, targets, g), got %d inputs", len(in))
	}
	z, tg, g := in[0], in[1], in[2]
	if z.Dtype() != tensor.F32 || z.Ndim() != 2 || tg.Ndim() != 1 {
		return refFallback()
	}
	b, c := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != b {
		return nil, fmt.Errorf("metal: crossentropy-backward targets len %d != batch %d", tg.Shape()[0], b)
	}
	if b == 0 || c == 0 {
		return refFallback()
	}
	pa, _ := attrs.(backend.CrossEntropyAttrs)
	if !pa.IsUnmaskedMean() {
		// This kernel folds LabelSmoothing/ZLoss in but has no notion of masked rows or a
		// non-mean reduction (both change the row set AND the divisor) → reference (§I4).
		return refFallback()
	}
	zc := z.Contiguous()
	tf := make([]float32, b) // targets → f32 indices (any tg dtype)
	for i := range tf {
		tf[i] = float32(tg.AtF64(i))
	}
	dz := tensor.New(tensor.F32, z.Shape())
	rc := C.mtl_crossentropy_backward_f32(
		(*C.float)(&zc.Storage().F32()[0]),
		(*C.float)(&tf[0]),
		(*C.float)(&dz.Storage().F32()[0]),
		C.int(b), C.int(c), C.float(g.AtF64()), C.float(pa.LabelSmoothing), C.float(pa.ZLoss),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: crossentropy-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dz}, nil
}

// softmaxF32 computes a numerically-stable softmax over the last axis on the GPU (§V12),
// one Metal thread per row. f32-only; empty tensors fall back to the reference (§I4). Keeps
// logits/scores resident on the GPU (e.g. before sampling) instead of a CPU round-trip.
func softmaxF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpSoftmax, in, attrs)
	}
	if len(in) != 1 {
		return nil, fmt.Errorf("metal: softmax wants 1 input, got %d", len(in))
	}
	x := in[0]
	if x.Dtype() != tensor.F32 || x.Ndim() < 1 {
		return refFallback()
	}
	d := x.Shape()[x.Ndim()-1]
	rows := 0
	if d > 0 {
		rows = x.Numel() / d
	}
	if rows == 0 || d == 0 {
		return refFallback()
	}
	xc := x.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_softmax_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(d),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: softmax failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// layernormF32 computes LayerNorm on the GPU (torch semantics): y = (x−mean)/√(var+eps)·γ + β
// over the last axis, one Metal thread per row. Inputs (x[...,d], gamma[d], beta[d]); f32-only,
// falling back to the reference (§I4) for empty tensors. Complements the GPU RMSNorm (§T324).
func layernormF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpLayerNorm, in, attrs)
	}
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: layernorm wants (x, gamma, beta), got %d inputs", len(in))
	}
	x, gamma, beta := in[0], in[1], in[2]
	if x.Dtype() != tensor.F32 || gamma.Dtype() != tensor.F32 || beta.Dtype() != tensor.F32 || x.Ndim() < 1 {
		return refFallback()
	}
	d := x.Shape()[x.Ndim()-1]
	if gamma.Ndim() != 1 || gamma.Shape()[0] != d || beta.Ndim() != 1 || beta.Shape()[0] != d {
		return nil, fmt.Errorf("metal: layernorm gamma/beta must be [%d], got %v/%v", d, gamma.Shape(), beta.Shape())
	}
	rows := 0
	if d > 0 {
		rows = x.Numel() / d
	}
	if rows == 0 || d == 0 {
		return refFallback()
	}
	pa, _ := attrs.(backend.NormAttrs)
	pa = pa.WithDefaults()
	xc, gc, bc := x.Contiguous(), gamma.Contiguous(), beta.Contiguous()
	out := tensor.New(tensor.F32, x.Shape())
	rc := C.mtl_layernorm_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&gc.Storage().F32()[0]),
		(*C.float)(&bc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(rows), C.int(d), C.float(pa.Eps),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: layernorm failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// conv2dBackwardF32 is the conv2d backward on the GPU (§T101): (X,W,dO) → (dX,dW,dBias).
// Compute-bound (§C3); one thread per output-gradient element scatters into the shared
// dX/dW/dBias with float atomics. f32-only; the reference serves other dtypes via the
// dispatch fallback (§I4). Dispatched by conv2d's VJP → CV training runs on the GPU.
func conv2dBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: conv2d-backward wants (X,W,dO), got %d inputs", len(in))
	}
	x, w, dO := in[0], in[1], in[2]
	for _, t := range in {
		if t.Ndim() != 4 || t.Dtype() != tensor.F32 {
			return nil, fmt.Errorf("metal: conv2d-backward needs rank-4 f32")
		}
	}
	n, c, h, wd := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	f, wc, kh, kw := w.Shape()[0], w.Shape()[1], w.Shape()[2], w.Shape()[3]
	if wc != c {
		return nil, fmt.Errorf("metal: conv2d-backward channel mismatch x C=%d vs w C=%d", c, wc)
	}
	ho, wo := dO.Shape()[2], dO.Shape()[3]
	pa, _ := attrs.(backend.ConvAttrs)
	pa = pa.WithDefaults()

	xc, wcont, dc := x.Contiguous(), w.Contiguous(), dO.Contiguous()
	dX := tensor.New(tensor.F32, x.Shape())
	dW := tensor.New(tensor.F32, w.Shape())
	dB := tensor.New(tensor.F32, tensor.Shape{f})
	rc := C.mtl_conv2d_backward_f32(
		(*C.float)(&xc.Storage().F32()[0]),
		(*C.float)(&wcont.Storage().F32()[0]),
		(*C.float)(&dc.Storage().F32()[0]),
		(*C.float)(&dX.Storage().F32()[0]),
		(*C.float)(&dW.Storage().F32()[0]),
		(*C.float)(&dB.Storage().F32()[0]),
		C.int(n), C.int(c), C.int(h), C.int(wd), C.int(f), C.int(kh), C.int(kw),
		C.int(pa.Stride), C.int(pa.Pad), C.int(ho), C.int(wo),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: conv2d-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dX, dW, dB}, nil
}

// conv2dF32 is 2-D convolution on the GPU (§T88): X[N,C,H,W] ⋆ W[F,C,KH,KW] (+
// optional per-filter bias) → [N,F,ho,wo]. Compute-bound (O(N·F·ho·wo·C·KH·KW)),
// so it clears the §C3 offload gate. f32-only; the reference serves other dtypes
// via the dispatch fallback (§I4). Forward only — the conv backward stays on the
// reference for now.
func conv2dF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 && len(in) != 3 {
		return nil, fmt.Errorf("metal: conv2d wants (x, w[, bias]), got %d inputs", len(in))
	}
	x, w := in[0], in[1]
	if x.Ndim() != 4 || w.Ndim() != 4 {
		return nil, fmt.Errorf("metal: conv2d needs x[N,C,H,W] and w[F,C,KH,KW], got %v/%v", x.Shape(), w.Shape())
	}
	if x.Dtype() != tensor.F32 || w.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: conv2d is f32-only")
	}
	n, c, h, wd := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	f, wc, kh, kw := w.Shape()[0], w.Shape()[1], w.Shape()[2], w.Shape()[3]
	if wc != c {
		return nil, fmt.Errorf("metal: conv2d channel mismatch x C=%d vs w C=%d", c, wc)
	}
	// per-filter bias: use the caller's, else a zero vector (kernel always adds B[f]).
	bias := make([]float32, f)
	if len(in) == 3 {
		b := in[2]
		if b.Ndim() != 1 || b.Shape()[0] != f || b.Dtype() != tensor.F32 {
			return nil, fmt.Errorf("metal: conv2d bias must be f32 [%d], got %v", f, b.Shape())
		}
		copy(bias, b.Contiguous().Storage().F32())
	}
	pa, _ := attrs.(backend.ConvAttrs)
	pa = pa.WithDefaults()
	s, p := pa.Stride, pa.Pad
	if s < 1 || p < 0 {
		return nil, fmt.Errorf("metal: conv2d invalid stride %d / pad %d", s, p)
	}
	ho := (h+2*p-kh)/s + 1
	wo := (wd+2*p-kw)/s + 1
	if ho < 1 || wo < 1 {
		return nil, fmt.Errorf("metal: conv2d output would be empty (%dx%d)", ho, wo)
	}

	xc, wcont := x.Contiguous(), w.Contiguous()
	out := tensor.New(tensor.F32, tensor.Shape{n, f, ho, wo})
	xp := (*C.float)(&xc.Storage().F32()[0])
	wp := (*C.float)(&wcont.Storage().F32()[0])
	bp := (*C.float)(&bias[0])
	op := (*C.float)(&out.Storage().F32()[0])
	var rc C.int
	if convUseMPS {
		// Apple's native MPSGraph convolution (§T620) — the live path.
		rc = C.mtl_conv2d_mps_f32(xp, wp, bp, op,
			C.int(n), C.int(c), C.int(h), C.int(wd), C.int(f), C.int(kh), C.int(kw),
			C.int(s), C.int(p), C.int(ho), C.int(wo))
	} else {
		// im2col + MPS-GEMM lowering — kept as a fallback and for A/B measurement.
		rc = C.mtl_conv2d_f32(xp, wp, bp, op,
			C.int(n), C.int(c), C.int(h), C.int(wd), C.int(f), C.int(kh), C.int(kw),
			C.int(s), C.int(p), C.int(ho), C.int(wo))
	}
	if rc != 0 {
		return nil, fmt.Errorf("metal: conv2d failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// convUseMPS routes conv2d forward through Apple's native MPSGraph convolution
// (§T620) instead of the im2col+MPS-GEMM lowering. Native MPS is the default
// (measured faster on the benchmarked shapes); the im2col path stays reachable as
// a fallback and for same-machine A/B measurement (metal_test.go toggles this).
var convUseMPS = true

// SetConvCacheCap sets the effective shape-keyed conv-graph cache cap (§T622), clears all
// resident graphs, and returns the previous cap. cap is clamped to [1,16]; cap==1 reproduces
// the pre-§T622 single last-shape cache (recompile per shape). Benchmark/A-B knob (see the
// Conv2DMultiShape benchmarks) — not part of the stable op surface.
func SetConvCacheCap(cap int) int { return int(C.mtl_conv_cache_cap_set(C.int(cap))) }

// setMatMulNoCopy selects zero-copy operand wrapping (true, default) or the pooled-copy
// path (false) for the standalone matmul, returning the previous value. Interleaved
// same-process A/B measurement hook (internal tests only).
func setMatMulNoCopy(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_matmul_nocopy_set(C.int(v)) == 1
}

// SetAttnCacheCap sets the effective shape-keyed attention-graph cache cap (§T622), clears all
// resident graphs, and returns the previous cap. cap is clamped to [1,16]; cap==1 reproduces the
// pre-§T622 single last-shape cache (recompile per prefill length). Benchmark/A-B knob.
func SetAttnCacheCap(cap int) int { return int(C.mtl_attn_cache_cap_set(C.int(cap))) }

// SetQ4KCooperative selects the simdgroup-cooperative resident Q4_K matvec
// (true, default) or the historical one-thread-per-output kernel (false), and
// returns the previous setting. It is a same-process forced-off measurement
// hook; devices that cannot compile the cooperative pipeline keep the scalar
// fallback regardless of this setting.
func SetQ4KCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q4k_cooperative_set(C.int(v)) == 1
}

// SetCoopMaxM sets the batch limit for cooperative quantized matvecs. Scratch knob
// for probing the traffic crossover: cooperative re-reads the quantized weight per row (M x 0.626
// GiB on TinyLlama) while expand-then-GEMM reads the f16 expansion once (2.228 GiB), so the two
// should cross near M=3.56.
func SetCoopMaxM(m int) { C.mtl_set_coop_max_m(C.int(m)) }

// SetQ4_0Cooperative selects the SIMD-group-cooperative resident Q4_0 M=1 matvec and
// returns the previous setting. Lanes 0-15 take the low nibble of block byte L and
// lanes 16-31 the high nibble of byte L-16, matching Q4_0's x[i]/x[i+16] packing, so
// each lane owns one element per block. Exposed for the A/B control.
func SetQ4_0Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q4_0_cooperative_set(C.int(v)) == 1
}

// SetQ4_1Cooperative selects the two-SIMD-group affine Q4_1 kernel and returns the previous
// setting. It is exposed for same-binary correctness and performance controls.
func SetQ4_1Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q4_1_cooperative_set(C.int(v)) == 1
}

// SetIQ4NLCooperative selects the two-SIMD-group nonlinear IQ4_NL kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ4NLCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq4_nl_cooperative_set(C.int(v)) == 1
}

// SetIQ4XSCooperative selects the two-SIMD-group nonlinear IQ4_XS kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ4XSCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq4_xs_cooperative_set(C.int(v)) == 1
}

// SetIQ2XXSCooperative selects the two-SIMD-group IQ2_XXS kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ2XXSCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq2_xxs_cooperative_set(C.int(v)) == 1
}

// SetIQ2XSCooperative selects the two-SIMD-group IQ2_XS kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ2XSCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq2_xs_cooperative_set(C.int(v)) == 1
}

// SetIQ2SCooperative selects the two-SIMD-group IQ2_S kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ2SCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq2_s_cooperative_set(C.int(v)) == 1
}

// SetTQ1Cooperative selects the two-SIMD-group TQ1_0 kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetTQ1Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_tq1_cooperative_set(C.int(v)) == 1
}

// SetTQ2Cooperative selects the two-SIMD-group TQ2_0 kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetTQ2Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_tq2_cooperative_set(C.int(v)) == 1
}

// SetMXFP4Cooperative selects the two-SIMD-group MXFP4 kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetMXFP4Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_mxfp4_cooperative_set(C.int(v)) == 1
}

// SetQ1Cooperative selects the two-SIMD-group Q1_0 kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetQ1Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q1_cooperative_set(C.int(v)) == 1
}

// SetIQ1SCooperative selects the two-SIMD-group IQ1_S kernel and returns the
// previous state. Unsupported devices retain the scalar implementation.
func SetIQ1SCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq1_s_cooperative_set(C.int(v)) == 1
}

// SetIQ1MCooperative selects the two-SIMD-group IQ1_M kernel and returns the
// previous state. Unsupported devices retain the scalar implementation.
func SetIQ1MCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq1_m_cooperative_set(C.int(v)) == 1
}

// SetIQ3XXSCooperative selects the two-SIMD-group IQ3_XXS kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ3XXSCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq3_xxs_cooperative_set(C.int(v)) == 1
}

// SetIQ3SCooperative selects the two-SIMD-group IQ3_S kernel and returns the
// previous setting. It is exposed for same-binary correctness and performance controls.
func SetIQ3SCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_iq3_s_cooperative_set(C.int(v)) == 1
}

// SetQ8_0Cooperative selects the SIMD-group-cooperative resident Q8_0 M=1 matvec and
// returns the previous setting. Exposed for the A/B control; see the kernel comment
// for why Q8_0 is a boundary case for the cooperative transform.
func SetQ8_0Cooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q8_0_cooperative_set(C.int(v)) == 1
}

// SetQ2KCooperative selects the SIMD-group-cooperative resident Q2_K M=1 matvec and
// returns the previous setting. Q2_K shares Q3_K's 16-scale-group layout, so the 32
// lanes of a SIMD group pair up two-per-group and each lane stays inside one scale.
// Devices without a 32-lane SIMD width keep the scalar path, and this hook forces it
// off for the A/B control.
//
// Results match the scalar kernel within the 2e-5 relative bar the sibling
// cooperative kernels use: the per-element arithmetic is identical, only the
// summation order differs.
func SetQ2KCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q2k_cooperative_set(C.int(v)) == 1
}

// SetQ2KWordLoad selects alignment-safe scalar-word quant loads in eligible
// cooperative Q2_K M=1 kernels and returns the previous setting. The historical
// cooperative kernel remains the same-process performance control below the
// measured K*N threshold and whenever this hook disables the candidate.
func SetQ2KWordLoad(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q2k_word_load_set(C.int(v)) == 1
}

// q2KWordLoadActive reports whether native Q2_K selectors choose the candidate.
func q2KWordLoadActive(m, k, n int) bool {
	return C.mtl_q2k_word_load_active(C.int(m), C.int(k), C.int(n)) == 1
}

// SetQ3KCooperative selects the SIMD-group-cooperative resident Q3_K M=1 matvec and
// returns the previous setting. Q3_K splits a 256-superblock into 16 scale groups of
// 16 elements, so the 32 lanes of a SIMD group pair up two-per-group and each lane
// stays inside one scale. Devices without a 32-lane SIMD width keep the scalar path,
// and this hook forces it off for the A/B control.
//
// Results match the scalar kernel within the 2e-5 relative bar the sibling
// cooperative kernels use: the per-element arithmetic is identical, only the
// summation order differs.
func SetQ3KCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q3k_cooperative_set(C.int(v)) == 1
}

// SetQ5KCooperative selects the SIMD-group-cooperative resident Q5_K M=1 matvec
// and returns the previous setting. At M=1 the scalar kernel gives work to only N
// threads, each walking all of K; the cooperative kernel gives one output row to a
// SIMD group whose 32 lanes split that row's K. Devices without a 32-lane SIMD width
// keep the scalar path, and this hook forces it off for the A/B control.
//
// Results match the scalar kernel within the 2e-5 relative bar the Q4_K and Q6_K
// cooperative kernels use — the per-element arithmetic is identical, only the
// summation order differs (per-lane partials reduced by simd_sum).
func SetQ5KCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q5k_cooperative_set(C.int(v)) == 1
}

// SetQ5KWideLoad selects aligned vector loads in the cooperative Q5_K M=1
// kernel and returns the previous setting. The historical cooperative kernel
// remains available as the same-process performance control. Unsupported
// devices and non-decode shapes transparently retain the existing route.
func SetQ5KWideLoad(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q5k_wide_load_set(C.int(v)) == 1
}

// q5KWideLoadActive reports whether a Q5_K call selects the vector-load pipeline.
// Tests use the same native predicate as every host and resident selector,
// avoiding hot-path route counters solely for observability.
func q5KWideLoadActive(m, k, n int) bool {
	return C.mtl_q5k_wide_load_active(C.int(m), C.int(k), C.int(n)) == 1
}

// SetQ6KCooperative selects the SIMD-group-cooperative resident Q6_K M=1
// matvec (true, default) or its historical scalar-K control (false), returning
// the previous setting. M>1 and unsupported devices always retain scalar.
func SetQ6KCooperative(on bool) bool {
	v := 0
	if on {
		v = 1
	}
	return C.mtl_q6k_cooperative_set(C.int(v)) == 1
}

// mhaBackwardF32 is the GPU SDPA backward (§T86): (Q,K,V,dO) → (dQ,dK,dV). It
// serves the same subset as the forward (heads, GQA, causal, sliding window §T128,
// attn-scale) and falls back to the reference (§I4) for ALiBi/dk>128/degenerate
// shapes, non-f32, or a GPU without float-atomic support. Dispatched by the mha VJP,
// so attention training runs on the GPU when the tape's backend is metal.
func mhaBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	refFallback := func() ([]*tensor.Tensor, error) {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpMHABackward, in, attrs)
	}
	if len(in) != 4 {
		return nil, fmt.Errorf("metal: mha-backward wants (Q,K,V,dO), got %d inputs", len(in))
	}
	q, k, v, dO := in[0], in[1], in[2], in[3]
	for _, x := range in {
		if x.Ndim() != 2 || x.Dtype() != tensor.F32 {
			return nil, fmt.Errorf("metal: mha-backward needs rank-2 f32")
		}
	}
	p, _ := attrs.(backend.AttnAttrs)
	p = p.WithDefaults()

	seq, dm := q.Shape()[0], q.Shape()[1]
	sk := k.Shape()[0]
	batch := p.Batch
	if batch < 1 || seq%batch != 0 || sk%batch != 0 {
		return nil, fmt.Errorf("metal: mha-backward batch %d must divide Q/K rows %d/%d", batch, seq, sk)
	}
	if sk != seq {
		return refFallback() // KV-cache is inference-only; ref returns the clear error
	}
	heads := p.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("metal: mha-backward dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := p.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("metal: mha-backward heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	dkv := kvHeads * dk
	if k.Shape()[1] != dkv || !v.Shape().Equal(k.Shape()) || !dO.Shape().Equal(q.Shape()) {
		return nil, fmt.Errorf("metal: mha-backward shape mismatch")
	}
	if p.ALiBi || dk > 128 || seq == 0 {
		return refFallback()
	}

	scale := p.Scale / math.Sqrt(float64(dk))
	causal := 0
	if p.Causal {
		causal = 1
	}
	qc, kc, vc, dc := q.Contiguous(), k.Contiguous(), v.Contiguous(), dO.Contiguous()
	dQ := tensor.New(tensor.F32, q.Shape())
	dK := tensor.New(tensor.F32, k.Shape())
	dV := tensor.New(tensor.F32, v.Shape())
	if batch > 1 && p.Window == 0 {
		perSeq := seq / batch
		rc := C.mtl_mha_backward_mpsgraph_batched(
			(*C.float)(&qc.Storage().F32()[0]),
			(*C.float)(&kc.Storage().F32()[0]),
			(*C.float)(&vc.Storage().F32()[0]),
			(*C.float)(&dc.Storage().F32()[0]),
			(*C.float)(&dQ.Storage().F32()[0]),
			(*C.float)(&dK.Storage().F32()[0]),
			(*C.float)(&dV.Storage().F32()[0]),
			C.int(batch), C.int(perSeq), C.int(dm), C.int(heads), C.int(dk),
			C.int(causal), C.int(kvHeads), C.float(scale),
		)
		if rc == 0 {
			return []*tensor.Tensor{dQ, dK, dV}, nil
		}
		// Preserve the established per-sequence route if graph creation or execution is unavailable.
	}
	if batch > 1 {
		perSeq := seq / batch
		qs, ks, vs, ds := qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), dc.Storage().F32()
		dqs, dks, dvs := dQ.Storage().F32(), dK.Storage().F32(), dV.Storage().F32()
		for b := range batch {
			q0 := b * perSeq * dm
			kv0 := b * perSeq * dkv
			var rc C.int
			if p.Window == 0 {
				rc = C.mtl_mha_backward_mps(
					(*C.float)(&qs[q0]), (*C.float)(&ks[kv0]), (*C.float)(&vs[kv0]), (*C.float)(&ds[q0]),
					(*C.float)(&dqs[q0]), (*C.float)(&dks[kv0]), (*C.float)(&dvs[kv0]),
					C.int(perSeq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale),
				)
			} else {
				rc = C.mtl_mha_backward_f32(
					(*C.float)(&qs[q0]), (*C.float)(&ks[kv0]), (*C.float)(&vs[kv0]), (*C.float)(&ds[q0]),
					(*C.float)(&dqs[q0]), (*C.float)(&dks[kv0]), (*C.float)(&dvs[kv0]),
					C.int(perSeq), C.int(perSeq), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk),
					C.int(causal), C.int(p.Window), C.float(scale),
				)
			}
			if int(rc) == -5 {
				return refFallback()
			}
			if rc != 0 {
				return nil, fmt.Errorf("metal: batched mha-backward failed at sequence %d (code %d)", b, int(rc))
			}
		}
		return []*tensor.Tensor{dQ, dK, dV}, nil
	}
	if p.Window == 0 {
		// MPS-matmul backward (§T399, GQA §T400): dV=Pᵀ·dO, dP=dO·Vᵀ, dS=softmax-jacobian(P,dP),
		// dQ=scale·dS·K, dK=scale·dSᵀ·Q — the backward analog of the §T394 forward. Measured 27.3× over
		// the hand flash-backward (75→2.75ms at 512×8×64), the GPT training-step bottleneck (§T399: bwd
		// was 54× the fwd; wiring → training 2.04×). GQA dK/dV accumulate via MPS beta=1 (§T400).
		// Sliding-window stays on the atomic flash-backward below.
		rc := C.mtl_mha_backward_mps(
			(*C.float)(&qc.Storage().F32()[0]),
			(*C.float)(&kc.Storage().F32()[0]),
			(*C.float)(&vc.Storage().F32()[0]),
			(*C.float)(&dc.Storage().F32()[0]),
			(*C.float)(&dQ.Storage().F32()[0]),
			(*C.float)(&dK.Storage().F32()[0]),
			(*C.float)(&dV.Storage().F32()[0]),
			C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: mha-backward (MPS path) failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{dQ, dK, dV}, nil
	}
	rc := C.mtl_mha_backward_f32(
		(*C.float)(&qc.Storage().F32()[0]),
		(*C.float)(&kc.Storage().F32()[0]),
		(*C.float)(&vc.Storage().F32()[0]),
		(*C.float)(&dc.Storage().F32()[0]),
		(*C.float)(&dQ.Storage().F32()[0]),
		(*C.float)(&dK.Storage().F32()[0]),
		(*C.float)(&dV.Storage().F32()[0]),
		C.int(seq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk),
		C.int(causal), C.int(p.Window), C.float(scale),
	)
	if int(rc) == -5 {
		return refFallback() // GPU lacks float-atomic pipeline
	}
	if rc != 0 {
		return nil, fmt.Errorf("metal: mha-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{dQ, dK, dV}, nil
}

// mhaF32 is fused multi-head scaled-dot-product attention on the GPU (§T85, the
// forward of §T32). It serves the common case — heads, GQA/MQA kv_heads, causal
// mask, sliding-window attention (§T114) and the YaRN attn-scale — and honestly
// falls back to the reference backend (§I4) for the features the kernel does not
// implement (ALiBi bias), for a per-head dim dk>128, or for degenerate shapes.
// Training/prefill shapes (sq==sk, no window) route to the single-pass
// FlashAttention kernel — same math, ~1.6× faster (§T340).
func mhaF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: mha wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	if q.Ndim() != 2 || k.Ndim() != 2 || v.Ndim() != 2 {
		return nil, fmt.Errorf("metal: mha needs rank-2 [seq,dmodel]")
	}
	if q.Dtype() != tensor.F32 || k.Dtype() != tensor.F32 || v.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: mha is f32-only")
	}
	p, _ := attrs.(backend.AttnAttrs)
	p = p.WithDefaults()

	sq, dm := q.Shape()[0], q.Shape()[1]
	sk := k.Shape()[0]
	batch := p.Batch
	if batch < 1 || sq%batch != 0 || sk%batch != 0 {
		return nil, fmt.Errorf("metal: mha batch %d must divide Q/K rows %d/%d", batch, sq, sk)
	}
	qSeq, kvSeq := sq/batch, sk/batch
	heads := p.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("metal: mha dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := p.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("metal: mha heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	dkv := kvHeads * dk
	if k.Shape()[1] != dkv || !v.Shape().Equal(k.Shape()) {
		return nil, fmt.Errorf("metal: mha K/V must be [sk,%d], got %v/%v", dkv, k.Shape(), v.Shape())
	}
	if qSeq > kvSeq {
		return nil, fmt.Errorf("metal: mha per-batch query len %d exceeds key len %d", qSeq, kvSeq)
	}
	// Wide attention uses the rectangular kernel, which tiles
	// the output channels instead of keeping a full head in registers.
	if !p.ALiBi && batch == 1 && sq > 0 && (dk == 256 || dk == 512) {
		return mhaWideF32(q, k, v, p, dk)
	}
	// Unsupported feature or shape → reference backend, same result (§I4).
	if p.ALiBi || dk > 128 || sq == 0 || sk == 0 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpMHA, in, attrs)
	}

	scale := p.Scale / math.Sqrt(float64(dk))
	causal := 0
	if p.Causal {
		causal = 1
	}
	qc, kc, vc := q.Contiguous(), k.Contiguous(), v.Contiguous()
	out := tensor.New(tensor.F32, tensor.Shape{sq, dm})
	if batch > 1 {
		if qSeq != kvSeq || p.Window != 0 {
			return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpMHA, in, attrs)
		}
		rc := C.mtl_mha_mpsgraph_batched(
			(*C.float)(&qc.Storage().F32()[0]),
			(*C.float)(&kc.Storage().F32()[0]),
			(*C.float)(&vc.Storage().F32()[0]),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(batch), C.int(qSeq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: batched mha (MPSGraph path) failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
	if sq == sk && p.Window == 0 {
		// Training/prefill fast path: all heads batched in ONE MPSGraph run (Q·Kᵀ → causal
		// softmax → P·V). Same scale/causal/kvHeads, so YaRN attn-scale and GQA carry over.
		// §B56 FIX: the earlier default (mtl_mha_mps, per-head strided MPSMatrix two-matmul with a
		// materialized [seq,seq] scratch) returns NON-DETERMINISTIC WRONG outputs at seq≥≈512 —
		// isolation ruled out scratch reuse AND encoder ordering (per-head/separate scratch buffers,
		// per-head kernels, and fully serialized per-stage command buffers all still reproduced it);
		// the strided-matmul path itself misbehaves at scale. MPSGraph (contiguous, no shared scratch)
		// is exact at every shape (seq 4…1024, verified by TestMetalMHAMPSGraphCrossReference) and
		// race-free. Decode and sliding windows use the two-pass kernel below.
		rc := C.mtl_mha_mpsgraph(
			(*C.float)(&qc.Storage().F32()[0]),
			(*C.float)(&kc.Storage().F32()[0]),
			(*C.float)(&vc.Storage().F32()[0]),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(sq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: mha (MPSGraph path) failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
	// Cooperative decode/prefill path (§T432, the per-op twin of the recorder's §T428/431 route):
	// the two-pass kernel below runs ONE thread per (head, query row) — ~serial in sk at small sq,
	// which made per-op KV-cache decode collapse at long contexts. Window stays on the two-pass.
	if p.Window == 0 && dk <= 128 && (causal != 0 || sq == 1) {
		rc := C.mtl_mha_decode_host(
			(*C.float)(&qc.Storage().F32()[0]),
			(*C.float)(&kc.Storage().F32()[0]),
			(*C.float)(&vc.Storage().F32()[0]),
			(*C.float)(&out.Storage().F32()[0]),
			C.int(sq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk),
			C.int(causal), C.float(scale),
		)
		if rc != 0 {
			return nil, fmt.Errorf("metal: mha (decode path) failed (code %d)", int(rc))
		}
		return []*tensor.Tensor{out}, nil
	}
	rc := C.mtl_mha_f32(
		(*C.float)(&qc.Storage().F32()[0]),
		(*C.float)(&kc.Storage().F32()[0]),
		(*C.float)(&vc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(sq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk),
		C.int(causal), C.int(p.Window), C.float(scale),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: mha failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

func mhaWideF32(q, k, v *tensor.Tensor, a backend.AttnAttrs, width int) ([]*tensor.Tensor, error) {
	var buffers [3]*DeviceBuffer
	for i, t := range [...]*tensor.Tensor{q, k, v} {
		c := t.Contiguous()
		b, err := NewDeviceBufferF32(c.Storage().F32()[c.Offset():][:c.Numel()])
		if err != nil {
			return nil, err
		}
		defer b.Release()
		buffers[i] = b
	}
	out, err := newZeroDeviceBuffer(q.Numel(), 4)
	if err != nil {
		return nil, err
	}
	defer out.Release()
	rec, err := NewRecorder()
	if err != nil {
		return nil, err
	}
	defer rec.Free()

	scale := float32(a.Scale / math.Sqrt(float64(width)))
	causal := int(boolToCInt(a.Causal))
	if err := rec.MHARect(buffers[0], buffers[1], buffers[2], out, q.Shape()[0], k.Shape()[0],
		a.Heads, a.KVHeads, width, width, causal, a.Window, scale); err != nil {
		return nil, err
	}
	if err := rec.Finish(); err != nil {
		return nil, err
	}
	result := tensor.New(tensor.F32, q.Shape())
	if err := out.DownloadF32(result.Storage().F32()); err != nil {
		return nil, err
	}
	return []*tensor.Tensor{result}, nil
}

// flashAttnF32 is FlashAttention-2 forward on the GPU (§T109, the GPU backend of the
// reference §T71 / §R72). One thread per (head, query row) streams the keys with the
// online-softmax recurrence, so — unlike mhaF32's two-pass softmax — no [seq,seq]
// score row is ever materialized (the flash memory win, which matters most on the
// GPU). It serves heads, GQA/MQA kv_heads and causal for Q [seq,dmodel], K,V
// [seq,kv_heads·dk] (sq==sk), and falls back to the reference (§I4) for a per-head dim
// dk>128 or degenerate shapes. Exact: equals mhaF32 up to float reassociation (verified
// by V-CROSS, §V3/§V11); block-invariant, so it ignores the Block hint.
func flashAttnF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: flashattn wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	if q.Ndim() != 2 || k.Ndim() != 2 || v.Ndim() != 2 {
		return nil, fmt.Errorf("metal: flashattn needs rank-2 [seq,dmodel]")
	}
	if q.Dtype() != tensor.F32 || k.Dtype() != tensor.F32 || v.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: flashattn is f32-only")
	}
	seq, dm := q.Shape()[0], q.Shape()[1]
	p, _ := attrs.(backend.AttnAttrs)
	p = p.WithDefaults()
	heads := p.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("metal: flashattn dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := p.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("metal: flashattn heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	dkv := kvHeads * dk
	// Q [seq,dm]; K,V [seq,kvHeads*dk] (GQA); FlashAttention requires sq==sk.
	if k.Shape()[0] != seq || !v.Shape().Equal(k.Shape()) || k.Shape()[1] != dkv {
		return nil, fmt.Errorf("metal: flashattn needs Q [seq,%d], K,V [seq,%d] (sq==sk), got %v/%v/%v", dm, dkv, q.Shape(), k.Shape(), v.Shape())
	}
	// Unsupported dim or degenerate shape → reference backend, same result (§I4).
	if dk > 128 || seq == 0 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpFlashAttn, in, attrs)
	}
	scale := 1 / math.Sqrt(float64(dk)) // reference flashattn scale (no YaRN attn_scale)
	causal := 0
	if p.Causal {
		causal = 1
	}
	qc, kc, vc := q.Contiguous(), k.Contiguous(), v.Contiguous()
	out := tensor.New(tensor.F32, tensor.Shape{seq, dm})
	rc := C.mtl_flashattn_f32(
		(*C.float)(&qc.Storage().F32()[0]),
		(*C.float)(&kc.Storage().F32()[0]),
		(*C.float)(&vc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: flashattn failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// retentionF32 runs the RetNet retention forward (§T172) on the GPU: O[L,d] = (QKᵀ ⊙ D)·V with the
// γ-decay mask D_nm=γ^(n−m). Q,K,V are [L,d] (a single head). One GPU thread per query row streams
// keys with a register acc[d]; falls back to the reference (§I4) for d>128, non-f32, or empty L. The
// heads/GroupNorm/gate of multi-scale retention are a block-level concern (this is the operator).
func retentionF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("metal: retention wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	if q.Ndim() != 2 || k.Ndim() != 2 || v.Ndim() != 2 {
		return nil, fmt.Errorf("metal: retention needs rank-2 [L,d]")
	}
	l, dk := q.Shape()[0], q.Shape()[1] // query/key dim
	dv := v.Shape()[1]                  // value dim (may differ — RetNet value expansion, §T178)
	if k.Shape()[0] != l || v.Shape()[0] != l || k.Shape()[1] != dk {
		return nil, fmt.Errorf("metal: retention needs Q,K [L,dk], V [L,dv]; got Q%v K%v V%v", q.Shape(), k.Shape(), v.Shape())
	}
	pa, _ := attrs.(backend.RetentionAttrs)
	// Unsupported dim / degenerate / non-f32 → reference (§I4). The kernel's register acc is [dv]
	// (must be ≤128); dk is unbounded (streamed, no per-key array). d_v≠d_k is native (§T178).
	if dv > 128 || l == 0 || q.Dtype() != tensor.F32 || k.Dtype() != tensor.F32 || v.Dtype() != tensor.F32 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpRetention, in, attrs)
	}
	qc, kc, vc := q.Contiguous(), k.Contiguous(), v.Contiguous()
	out := tensor.New(tensor.F32, tensor.Shape{l, dv})
	rc := C.mtl_retention_f32(
		(*C.float)(&qc.Storage().F32()[0]),
		(*C.float)(&kc.Storage().F32()[0]),
		(*C.float)(&vc.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(l), C.int(dk), C.int(dv), C.float(pa.Gamma),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: retention failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// retentionBackwardF32 runs the RetNet retention backward (§T174/§T191) on the GPU: (Q,K [L,dk], V,dO
// [L,dv]) → (dQ,dK [L,dk], dV [L,dv]). One thread per query row writes dQ directly and atomically
// accumulates dK/dV — so a Metal tape trains retention on-device, including the value-expanded
// (d_v≠d_k) RetNet block. Falls back to the reference (§I4) for dk>128/empty/non-f32.
func retentionBackwardF32(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 4 {
		return nil, fmt.Errorf("metal: retention-backward wants (Q,K,V,dO), got %d inputs", len(in))
	}
	q, k, v, dO := in[0], in[1], in[2], in[3]
	for _, t := range in {
		if t.Ndim() != 2 {
			return nil, fmt.Errorf("metal: retention-backward needs rank-2 tensors")
		}
	}
	l, dk := q.Shape()[0], q.Shape()[1] // query/key dim
	dv := v.Shape()[1]                  // value dim (may differ — RetNet value expansion, §T191)
	if k.Shape()[0] != l || k.Shape()[1] != dk || v.Shape()[0] != l || dO.Shape()[0] != l || dO.Shape()[1] != dv {
		return nil, fmt.Errorf("metal: retention-backward needs Q,K [L,dk], V,dO [L,dv]; got Q%v K%v V%v dO%v", q.Shape(), k.Shape(), v.Shape(), dO.Shape())
	}
	pa, _ := attrs.(backend.RetentionAttrs)
	// Unsupported dim / non-f32 → reference (§I4). The kernel's register dQ accumulator is [dk]
	// (must be ≤128); dv is streamed (unbounded). d_v≠d_k is native (§T191).
	if dk > 128 || l == 0 || q.Dtype() != tensor.F32 || k.Dtype() != tensor.F32 || v.Dtype() != tensor.F32 || dO.Dtype() != tensor.F32 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpRetentionBackward, in, attrs)
	}
	qc, kc, vc, dc := q.Contiguous(), k.Contiguous(), v.Contiguous(), dO.Contiguous()
	gq := tensor.New(tensor.F32, tensor.Shape{l, dk})
	gk := tensor.New(tensor.F32, tensor.Shape{l, dk})
	gv := tensor.New(tensor.F32, tensor.Shape{l, dv})
	rc := C.mtl_retention_backward_f32(
		(*C.float)(&qc.Storage().F32()[0]),
		(*C.float)(&kc.Storage().F32()[0]),
		(*C.float)(&vc.Storage().F32()[0]),
		(*C.float)(&dc.Storage().F32()[0]),
		(*C.float)(&gq.Storage().F32()[0]),
		(*C.float)(&gk.Storage().F32()[0]),
		(*C.float)(&gv.Storage().F32()[0]),
		C.int(l), C.int(dk), C.int(dv), C.float(pa.Gamma),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: retention-backward failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{gq, gk, gv}, nil
}

func matmulF32(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("metal: matmul wants 2 inputs, got %d", len(in))
	}
	a, b := in[0], in[1]
	if a.Ndim() != 2 || b.Ndim() != 2 {
		return nil, fmt.Errorf("metal: matmul needs rank-2, got %dD and %dD", a.Ndim(), b.Ndim())
	}
	if a.Dtype() != tensor.F32 || b.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("metal: matmul is f32-only, got %v/%v", a.Dtype(), b.Dtype())
	}
	m, k := a.Shape()[0], a.Shape()[1]
	k2, n := b.Shape()[0], b.Shape()[1]
	if k != k2 {
		return nil, fmt.Errorf("metal: inner dim mismatch %v · %v", a.Shape(), b.Shape())
	}
	if m == 0 || n == 0 || k == 0 {
		return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpMatMul, in, nil)
	}
	// A transposed VIEW of a contiguous matrix (the matmul backward's dO·Wᵀ, Xᵀ·dO) is
	// handed to MPS as a transpose FLAG on the contiguous base, instead of materializing
	// it with a CPU strided-gather copy (§T356, ~8ms/operand). transposedBase returns the
	// contiguous base + true when x is exactly a 2-D transpose; otherwise a Contiguous copy.
	ab, transA := transposedBase(a)
	bb, transB := transposedBase(b)
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	rc := C.mtl_matmul_f32(
		(*C.float)(&ab.Storage().F32()[0]),
		(*C.float)(&bb.Storage().F32()[0]),
		(*C.float)(&out.Storage().F32()[0]),
		C.int(m), C.int(k), C.int(n),
		boolToCInt(transA), boolToCInt(transB),
	)
	if rc != 0 {
		return nil, fmt.Errorf("metal: matmul failed (code %d)", int(rc))
	}
	return []*tensor.Tensor{out}, nil
}

// transposedBase reports whether x is exactly a 2-D transposed view of a contiguous,
// offset-0 matrix. If so it returns that contiguous base (whose data MPS reads with a
// transpose flag — no copy); otherwise it returns x.Contiguous() and false.
func transposedBase(x *tensor.Tensor) (*tensor.Tensor, bool) {
	if !x.IsContiguous() {
		if xt, err := x.Transpose(0, 1); err == nil && xt.IsContiguous() && xt.Offset() == 0 {
			return xt, true
		}
	}
	return x.Contiguous(), false
}

func boolToCInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// DeviceBuffer is a host-visible GPU-resident buffer (ADR-0019 Phase 1, §T367).
// Pass the pointer returned by the constructor and do not copy the buffer value.
// Ordinary buffers hold f32. NewDeviceBufferF16Zeros creates the specialized f16
// storage used only by the opt-in KV-cache path; arithmetic still accumulates in f32.
type DeviceBuffer struct {
	handle unsafe.Pointer
	n      int // logical element count
	bytes  int // bytes per logical element: 4=f32, 2=f16
}

// NewDeviceBufferF32 uploads data into a device-resident buffer.
func NewDeviceBufferF32(data []float32) (*DeviceBuffer, error) {
	if !Available() {
		return nil, fmt.Errorf("metal: no GPU (§V4)")
	}
	if len(data) == 0 {
		return &DeviceBuffer{bytes: 4}, nil
	}
	if len(data) > math.MaxInt32/4 {
		return nil, fmt.Errorf("metal: f32 buffer length %d exceeds Metal bridge limit", len(data))
	}
	h := C.mtl_devbuf_upload(unsafe.Pointer(&data[0]), C.int(len(data)*4))
	if h == nil {
		return nil, fmt.Errorf("metal: devbuf upload failed")
	}
	b := &DeviceBuffer{handle: h, n: len(data), bytes: 4}
	runtime.SetFinalizer(b, (*DeviceBuffer).Release) // safety net; callers should Release explicitly
	return b, nil
}

// NewDeviceBufferF16Zeros allocates n IEEE binary16 zero values in a retained
// Metal buffer. It is intentionally narrow: callers populate it on-device through
// Recorder.CopyF32ToF16 rather than exposing half storage through tensor.
func NewDeviceBufferF16Zeros(n int) (*DeviceBuffer, error) {
	return newZeroDeviceBuffer(n, 2)
}

func newZeroDeviceBuffer(n, bytesPerElement int) (*DeviceBuffer, error) {
	if !Available() {
		return nil, fmt.Errorf("metal: no GPU (§V4)")
	}
	if n < 0 || n > math.MaxInt32/bytesPerElement {
		return nil, fmt.Errorf("metal: invalid buffer length %d for %d-byte elements", n, bytesPerElement)
	}
	if n == 0 {
		return &DeviceBuffer{bytes: bytesPerElement}, nil
	}
	h := C.mtl_devbuf_alloc_zero(C.int(n * bytesPerElement))
	if h == nil {
		return nil, fmt.Errorf("metal: devbuf allocation failed")
	}
	b := &DeviceBuffer{handle: h, n: n, bytes: bytesPerElement}
	runtime.SetFinalizer(b, (*DeviceBuffer).Release)
	return b, nil
}

// Len returns the element count.
func (b *DeviceBuffer) Len() int { return b.n }

// ByteLen returns the physical storage size. An f16 KV cache therefore reports
// exactly half the bytes of an equal-length f32 buffer.
func (b *DeviceBuffer) ByteLen() int { return b.n * b.bytes }

// DownloadF32 copies the leading len(dst) elements of the buffer into dst (a prefix download —
// over-allocated scratch buffers, §T418, hand back just the rows a step produced). len(dst) must
// be ≤ Len().
func (b *DeviceBuffer) DownloadF32(dst []float32) error {
	if b.handle == nil || b.n == 0 || len(dst) == 0 {
		return nil
	}
	if len(dst) > b.n {
		return fmt.Errorf("metal: devbuf download dst len %d > %d", len(dst), b.n)
	}
	if b.bytes != 4 {
		return fmt.Errorf("metal: DownloadF32 requires f32 storage, got %d-byte elements", b.bytes)
	}
	rc := C.mtl_devbuf_download(b.handle, unsafe.Pointer(&dst[0]), C.int(len(dst)*4))
	if rc != 0 {
		return fmt.Errorf("metal: devbuf download failed (code %d)", int(rc))
	}
	return nil
}

// ArgmaxN returns the earliest maximum of the first n resident float32 values.
// A NaN in the first position selects index zero, as in the host greedy sampler.
func (b *DeviceBuffer) ArgmaxN(n int) (int, error) {
	if b.handle == nil || b.bytes != 4 || n < 1 || n > b.n || n > math.MaxInt32 {
		return 0, fmt.Errorf("metal: invalid buffer or count %d for ArgmaxN", n)
	}
	index := int(C.mtl_devbuf_greedy_index(b.handle, C.int(n)))
	if index < 0 {
		return 0, fmt.Errorf("metal: ArgmaxN failed (code %d)", index)
	}
	return index, nil
}

// ArgmaxRowsInto writes the earliest maximum of each consecutive row of width
// float32 values into indices. A NaN in the first position of a row selects zero
// for that row. The caller must wait for the buffer's writer before calling.
func (b *DeviceBuffer) ArgmaxRowsInto(width int, indices []int32) error {
	if b.handle == nil || b.bytes != 4 || width < 1 || width > math.MaxInt32 ||
		len(indices) == 0 || len(indices) > math.MaxInt32 || len(indices) > b.n/width {
		return fmt.Errorf("metal: invalid buffer or shape %d×%d for ArgmaxRowsInto", len(indices), width)
	}
	if rc := C.mtl_devbuf_greedy_rows(b.handle, C.int(width), C.int(len(indices)), (*C.int)(unsafe.Pointer(&indices[0]))); rc != 0 {
		return fmt.Errorf("metal: ArgmaxRowsInto failed (code %d)", int(rc))
	}
	return nil
}

// TopKN returns the k highest (index, value) pairs among the first n resident f32 elements. The
// Metal buffer uses Shared storage on Apple Silicon, so the bridge scans coherent UMA directly and
// materializes only O(k) result data in Go. Results are ordered by descending value, then ascending
// index for ties; k must be in [1,min(256,n)].
func (b *DeviceBuffer) TopKN(n, k int) ([]int32, []float32, error) {
	if b.handle == nil {
		return nil, nil, fmt.Errorf("metal: TopKN on released buffer")
	}
	if b.bytes != 4 {
		return nil, nil, fmt.Errorf("metal: TopKN requires f32 storage, got %d-byte elements", b.bytes)
	}
	if n < 1 || n > b.n {
		return nil, nil, fmt.Errorf("metal: TopKN n=%d out of range (1..%d)", n, b.n)
	}
	if k < 1 || k > 256 || k > n {
		return nil, nil, fmt.Errorf("metal: TopKN k=%d out of range for n=%d (1..min(256,n))", k, n)
	}
	indices := make([]int32, k)
	values := make([]float32, k)
	if err := b.TopKNInto(n, indices, values); err != nil {
		return nil, nil, err
	}
	return indices, values, nil
}

// TopKNInto is TopKN with caller-owned result storage. The equal-length index and value slices set
// k and may be reused across calls, avoiding two per-token allocations at a resident sampling boundary.
func (b *DeviceBuffer) TopKNInto(n int, indices []int32, values []float32) error {
	return b.TopKRowsInto(n, len(indices), nil, indices, values)
}

// TopKRowsInto selects the highest k scores in each of len(indices)/k
// consecutive rows of width elements. Indices are local to each row.
// Both output slices must have the same size. Wait for writes to finish first.
// If greedy is non-nil, it must have one flag per row. A nonzero flag
// writes only the argmax and its score to the first slot of that row.
func (b *DeviceBuffer) TopKRowsInto(width, k int, greedy, indices []int32, values []float32) error {
	if b.handle == nil || b.bytes != 4 || width < 1 || k < 1 || k > 256 || k > width ||
		len(indices) == 0 || len(indices) != len(values) || len(indices)%k != 0 {
		return fmt.Errorf("metal: invalid top-k buffers for width %d and k=%d", width, k)
	}
	rows := len(indices) / k
	if rows > b.n/width || rows > math.MaxInt32/width || (greedy != nil && len(greedy) != rows) {
		return fmt.Errorf("metal: invalid top-k shape %d×%d", rows, width)
	}
	rc := C.mtl_devbuf_topk_rows(b.handle, C.int(width), C.int(rows), C.int(k), (*C.int)(unsafe.Pointer(unsafe.SliceData(greedy))), (*C.int)(unsafe.Pointer(&indices[0])), (*C.float)(unsafe.Pointer(&values[0])))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: top-k selection failed (code %d)", int(rc))
	}
	return nil
}

// downloadF16Bits is the exact-storage test seam for the specialized KV cache. The public
// arithmetic API intentionally does not expose half tensors; tests still need to pin the on-device
// f32→binary16 rounding contract independently of downstream attention.
func (b *DeviceBuffer) downloadF16Bits(dst []uint16) error {
	if b.bytes != 2 {
		return fmt.Errorf("metal: f16 bit download requires 2-byte storage, got %d-byte elements", b.bytes)
	}
	if len(dst) > b.n {
		return fmt.Errorf("metal: f16 bit download dst len %d > %d", len(dst), b.n)
	}
	if len(dst) == 0 {
		return nil
	}
	if b.handle == nil {
		return fmt.Errorf("metal: f16 bit download from released buffer")
	}
	rc := C.mtl_devbuf_download(b.handle, unsafe.Pointer(&dst[0]), C.int(len(dst)*2))
	if rc != 0 {
		return fmt.Errorf("metal: f16 bit download failed (code %d)", int(rc))
	}
	return nil
}

// UploadF32 overwrites the buffer contents with src (host→device), reusing the buffer across
// steps without reallocating. src must hold at most Len() elements.
func (b *DeviceBuffer) UploadF32(src []float32) error {
	if b.handle == nil || len(src) == 0 {
		return nil
	}
	if len(src) > b.n {
		return fmt.Errorf("metal: devbuf upload src len %d > %d", len(src), b.n)
	}
	if b.bytes != 4 {
		return fmt.Errorf("metal: UploadF32 requires f32 storage, got %d-byte elements", b.bytes)
	}
	rc := C.mtl_devbuf_upload_into(b.handle, unsafe.Pointer(&src[0]), C.int(len(src)*4))
	if rc != 0 {
		return fmt.Errorf("metal: devbuf upload failed (code %d)", int(rc))
	}
	return nil
}

// Release frees the device buffer. Safe to call more than once.
func (b *DeviceBuffer) Release() {
	if b.handle != nil {
		C.mtl_devbuf_free(b.handle)
		b.handle = nil
	}
}

// batchDispatchBench runs `iters` trivial GPU dispatches, either as `iters` separate
// command buffers (oneBuffer=false, the current per-op model) or one command buffer
// (oneBuffer=true, the batched model). Used by the §T368 measurement to validate
// ADR-0019's premise that batching recovers the per-op round-trip overhead.
func batchDispatchBench(iters int, oneBuffer bool) {
	one := 0
	if oneBuffer {
		one = 1
	}
	C.mtl_batch_dispatch_bench(C.int(iters), C.int(one))
}

// mhaMPS runs the §T394 MPS-matmul attention forward over host slices (unexported; the cross-check
// + A/B live in internal tests). Q,O are [seq,dm]; K,V are [seq,kvHeads*dk].
func mhaMPS(q, k, v []float32, seq, dm, heads, dk, causal, kvHeads int, scale float32) ([]float32, error) {
	o := make([]float32, seq*dm)
	rc := C.mtl_mha_mps(
		(*C.float)(&q[0]), (*C.float)(&k[0]), (*C.float)(&v[0]), (*C.float)(&o[0]),
		C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale))
	if rc != 0 {
		return nil, fmt.Errorf("metal: mha_mps failed (%d)", int(rc))
	}
	return o, nil
}

// mhaBackwardMPS runs the §T399 MPS-matmul attention backward over host slices (unexported; the
// cross-check + A/B live in internal tests). All tensors [seq,dm]; MHA only (kvHeads==heads).
func mhaBackwardMPS(q, k, v, dO []float32, seq, dm, heads, dk, causal, kvHeads int, scale float32) (dQ, dK, dV []float32, err error) {
	kvLen := seq * kvHeads * dk
	dQ = make([]float32, seq*dm)
	dK = make([]float32, kvLen)
	dV = make([]float32, kvLen)
	rc := C.mtl_mha_backward_mps(
		(*C.float)(&q[0]), (*C.float)(&k[0]), (*C.float)(&v[0]), (*C.float)(&dO[0]),
		(*C.float)(&dQ[0]), (*C.float)(&dK[0]), (*C.float)(&dV[0]),
		C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale))
	if rc != 0 {
		return nil, nil, nil, fmt.Errorf("metal: mha_backward_mps failed (%d)", int(rc))
	}
	return dQ, dK, dV, nil
}

// mhaBackwardFlashHost runs the hand-written flash-backward over host slices (unexported; the §T399
// A/B baseline + cross-check oracle, itself ref-validated). All tensors [seq,dm]; kvHeads==heads.
func mhaBackwardFlashHost(q, k, v, dO []float32, seq, dm, heads, dk, causal, kvHeads int, scale float32) (dQ, dK, dV []float32, err error) {
	kvLen := seq * kvHeads * dk
	dQ = make([]float32, seq*dm)
	dK = make([]float32, kvLen)
	dV = make([]float32, kvLen)
	rc := C.mtl_mha_backward_f32(
		(*C.float)(&q[0]), (*C.float)(&k[0]), (*C.float)(&v[0]), (*C.float)(&dO[0]),
		(*C.float)(&dQ[0]), (*C.float)(&dK[0]), (*C.float)(&dV[0]),
		C.int(seq), C.int(seq), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk), C.int(causal), C.int(0), C.float(scale))
	if rc != 0 {
		return nil, nil, nil, fmt.Errorf("metal: mha_backward flash failed (%d)", int(rc))
	}
	return dQ, dK, dV, nil
}

// flashAttnHost runs the hand-written flash attention kernel over host slices (unexported; the
// §T394 A/B baseline). Q,O are [seq,dm]; K,V are [seq,kvHeads*dk].
func flashAttnHost(q, k, v []float32, seq, dm, heads, dk, causal, kvHeads int, scale float32) ([]float32, error) {
	o := make([]float32, seq*dm)
	rc := C.mtl_flashattn_f32(
		(*C.float)(&q[0]), (*C.float)(&k[0]), (*C.float)(&v[0]), (*C.float)(&o[0]),
		C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale))
	if rc != 0 {
		return nil, fmt.Errorf("metal: flashattn failed (%d)", int(rc))
	}
	return o, nil
}

// Recorder wraps one open Metal command buffer that record-mode ops (MatMul, RMSNorm, LayerNorm,
// RoPE, MHA, Unary, Binary, Blit) encode into over DeviceBuffers without a per-op commit/wait;
// Finish submits once. Metal's hazard tracking orders dependent buffer accesses within the buffer,
// so intermediates stay device-resident across a whole decode step (§T370, ADR-0019 Phase 2 — the
// batched-decode engine that is ~3× faster than per-op dispatch at realistic decode sizes, §T379).
type Recorder struct {
	handle             unsafe.Pointer
	concurrent         bool
	pendingBarrier     bool
	noWeightCache      bool
	batchWeightCache   bool
	rowWeightCache     bool
	fullPrecisionShort bool
	pendingGroups      []pendingQGroup
	slabHandles        []C.uintptr_t // reused only while encoding paged KV commands
	// hostEvent orders HostSync work; hostValue is its last encoded value.
	hostEvent unsafe.Pointer
	hostValue uint64
	hostTasks []func() error
}

const recorderProfileInlineLabels = 16

type recorderProfileLabelEntry struct {
	token uintptr
	owned string
}

type recorderProfileLabels struct {
	inline [recorderProfileInlineLabels]recorderProfileLabelEntry
	count  int
	rest   map[uintptr]string
	byText map[string]string
}

func (labels *recorderProfileLabels) own(token uintptr, native *C.char) string {
	for i := range labels.count {
		if token == labels.inline[i].token {
			return labels.inline[i].owned
		}
	}
	if owned, ok := labels.rest[token]; ok {
		return owned
	}
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(native)), int(C.MTL_RECORDER_PROFILE_LABEL_CAPACITY))
	n := 0
	for n < len(bytes) && bytes[n] != 0 {
		n++
	}
	view := unsafe.String(unsafe.SliceData(bytes), n)
	for i := range labels.count {
		if view == labels.inline[i].owned {
			if labels.count < len(labels.inline) {
				labels.inline[labels.count] = recorderProfileLabelEntry{token: token, owned: labels.inline[i].owned}
				labels.count++
			}
			return labels.inline[i].owned
		}
	}
	if owned, ok := labels.byText[view]; ok {
		labels.rest[token] = owned
		return owned
	}
	owned := strings.Clone(view)
	if labels.count < len(labels.inline) {
		labels.inline[labels.count] = recorderProfileLabelEntry{token: token, owned: owned}
		labels.count++
		return owned
	}
	if labels.rest == nil {
		labels.rest = make(map[uintptr]string)
		labels.byText = make(map[string]string)
	}
	labels.rest[token] = owned
	labels.byText[owned] = owned
	return owned
}

type recorderProfileIntoLabels recorderProfileLabels

func recorderProfileLabelView(native *C.char) string {
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(native)), int(C.MTL_RECORDER_PROFILE_LABEL_CAPACITY))
	n := 0
	for n < len(bytes) && bytes[n] != 0 {
		n++
	}
	return unsafe.String(unsafe.SliceData(bytes), n)
}

func (labels *recorderProfileIntoLabels) remember(token uintptr, owned string) {
	if labels.count < len(labels.inline) {
		labels.inline[labels.count] = recorderProfileLabelEntry{token: token, owned: owned}
		labels.count++
		return
	}
	if labels.rest == nil {
		labels.rest = make(map[uintptr]string)
		labels.byText = make(map[string]string)
	}
	labels.rest[token] = owned
	labels.byText[owned] = owned
}

func (labels *recorderProfileIntoLabels) ownExisting(existing string, token uintptr, native *C.char) string {
	for i := range labels.count {
		if token == labels.inline[i].token {
			return labels.inline[i].owned
		}
	}
	if owned, ok := labels.rest[token]; ok {
		return owned
	}
	view := recorderProfileLabelView(native)
	if existing != "" && view == existing {
		if labels.count < len(labels.inline) {
			labels.remember(token, existing)
		}
		return existing
	}
	for i := range labels.count {
		if view == labels.inline[i].owned {
			labels.remember(token, labels.inline[i].owned)
			return labels.inline[i].owned
		}
	}
	if owned, ok := labels.byText[view]; ok {
		labels.remember(token, owned)
		return owned
	}
	owned := strings.Clone(view)
	labels.remember(token, owned)
	return owned
}

func fillRecorderProfileEvents(p *backend.RecorderProfile, nativeEvents []C.mtl_recorder_profile_event_snapshot, tokens []C.uintptr_t) {
	var labels recorderProfileLabels
	for i := range p.Events {
		event := &nativeEvents[i]
		p.Events[i] = backend.RecorderProfileEvent{
			Label:       labels.own(uintptr(tokens[i]), &event.label[0]),
			StartOffset: time.Duration(uint64(event.startOffsetNS)),
			Ticks:       uint64(event.ticks),
			Duration:    time.Duration(uint64(event.durationNS)),
		}
		end := p.Events[i].StartOffset + p.Events[i].Duration
		if end > p.EventSpan {
			p.EventSpan = end
		}
	}
}

func fillRecorderProfileEventsInto(p *backend.RecorderProfile, nativeEvents []C.mtl_recorder_profile_event_snapshot, tokens []C.uintptr_t) {
	var labels recorderProfileIntoLabels
	for i := range p.Events {
		event := &nativeEvents[i]
		label := labels.ownExisting(p.Events[i].Label, uintptr(tokens[i]), &event.label[0])
		p.Events[i] = backend.RecorderProfileEvent{
			Label:       label,
			StartOffset: time.Duration(uint64(event.startOffsetNS)),
			Ticks:       uint64(event.ticks),
			Duration:    time.Duration(uint64(event.durationNS)),
		}
		end := p.Events[i].StartOffset + p.Events[i].Duration
		if end > p.EventSpan {
			p.EventSpan = end
		}
	}
}

// NewRecorder opens a Recorder (a fresh command buffer). Record ops into it, then Finish to submit
// and wait, and Free to release it. Not safe for concurrent use; drive one Recorder per goroutine.
func NewRecorder() (*Recorder, error) {
	r := new(Recorder)
	if err := r.Reset(); err != nil {
		return nil, err
	}
	return r, nil
}

// NewConcurrentRecorder opens the dependency-tracked production recorder used by eligible
// single-token decode graphs. SetConcurrentDecodeRecorder(false) keeps the same Go scheduling and
// barriers but opens the established per-dispatch recorder, providing an honest in-process A/B.
func NewConcurrentRecorder() (*Recorder, error) {
	r := new(Recorder)
	if err := r.ResetConcurrent(); err != nil {
		return nil, err
	}
	return r, nil
}

// Reset reopens a previously freed Recorder around a fresh standard command buffer. Reusing the Go
// wrapper avoids a hot-path heap allocation; the Metal command buffer itself remains strictly
// one-shot. Reset returns an error unless Free has released the previous command buffer first.
func (r *Recorder) Reset() error { return r.reset(false) }

// ResetConcurrent is Reset for the production decode recorder selected by
// SetConcurrentDecodeRecorder. The toggle is sampled for every fresh command buffer, matching
// NewConcurrentRecorder even when a benchmark changes the setting between calls.
func (r *Recorder) ResetConcurrent() error {
	return r.reset(concurrentDecodeRecorder.Load())
}

func (r *Recorder) reset(concurrent bool) error {
	if r == nil {
		return errors.New("metal: nil Recorder reset")
	}
	if r.handle != nil {
		return errors.New("metal: Recorder reset before Free")
	}
	var h unsafe.Pointer
	if concurrent {
		h = C.mtl_recorder_begin_concurrent()
	} else {
		h = C.mtl_recorder_begin()
	}
	if h == nil {
		if concurrent {
			return errors.New("metal: concurrent Recorder begin failed")
		}
		return errors.New("metal: Recorder begin failed")
	}
	r.handle = h
	r.concurrent = concurrent
	r.pendingBarrier = false
	r.pendingGroups = nil
	return nil
}

// SetConcurrentDecodeRecorder selects the dependency-tracked concurrent encoder for newly opened
// eligible decode recorders and returns the previous setting. Existing recorders are unchanged.
func SetConcurrentDecodeRecorder(on bool) bool { return concurrentDecodeRecorder.Swap(on) }

// Barrier orders every custom dispatch recorded before it before later custom dispatches. It is a
// native buffer-scope barrier only for a concurrent recorder and an intentional no-op otherwise.
func (r *Recorder) Barrier() error {
	if r == nil || r.handle == nil {
		return errors.New("metal: Recorder barrier after Free")
	}
	r.pendingBarrier = true
	return nil
}

func (r *Recorder) takeBarrier() C.int {
	if !r.pendingBarrier {
		return 0
	}
	r.pendingBarrier = false
	return 1
}

// NewProfilingRecorder opens a Recorder that measures explicit custom compute/blit encoder GPU
// time. maxEvents bounds the counter buffer (two timestamp samples per encoder); Apple GPU Family
// 8 permits 2048 timestamp event pairs in its 32 KiB counter-sample limit. Profiling is opt-in so
// NewRecorder retains its production allocation and latency characteristics.
func NewProfilingRecorder(maxEvents int) (*Recorder, error) {
	if maxEvents < 1 || maxEvents > 2048 {
		return nil, fmt.Errorf("metal: profiling recorder maxEvents=%d outside [1,2048]", maxEvents)
	}
	support := int(C.mtl_recorder_profile_support())
	if support != 0 {
		return nil, fmt.Errorf("metal: profiling recorder unsupported (code %d)", support)
	}
	h := C.mtl_recorder_begin_profile(C.int(maxEvents))
	if h == nil {
		return nil, fmt.Errorf("metal: profiling Recorder begin failed")
	}
	return &Recorder{handle: h}, nil
}

// Profile resolves a completed profiling recorder. Call it after Finish, or after Commit followed
// by Wait, and before Free. Calling it on a default recorder or an incomplete command buffer is an
// error; no partial timings are returned.
func (r *Recorder) Profile() (backend.RecorderProfile, error) {
	if r == nil || r.handle == nil {
		return backend.RecorderProfile{}, fmt.Errorf("metal: Recorder profile after Free")
	}
	var events *C.mtl_recorder_profile_event_snapshot
	var count, omittedMPS, omittedOverflow, omittedUnsupported C.int
	var frequency, commandDurationNS C.ulonglong
	rc := C.mtl_recorder_profile_snapshot(r.handle, &events, &count, &omittedMPS,
		&omittedOverflow, &omittedUnsupported, &frequency, &commandDurationNS)
	if rc != 0 {
		return backend.RecorderProfile{}, fmt.Errorf("metal: Recorder profile unavailable (code %d)", int(rc))
	}
	if count < 0 || count > 0 && events == nil {
		return backend.RecorderProfile{}, fmt.Errorf("metal: Recorder profile returned invalid event storage")
	}
	if count == 1 {
		event := events
		profileEvent := backend.RecorderProfileEvent{
			Label:       C.GoString(&event.label[0]),
			StartOffset: time.Duration(uint64(event.startOffsetNS)),
			Ticks:       uint64(event.ticks),
			Duration:    time.Duration(uint64(event.durationNS)),
		}
		return backend.RecorderProfile{
			Events:             []backend.RecorderProfileEvent{profileEvent},
			OmittedMPS:         int(omittedMPS),
			OmittedOverflow:    int(omittedOverflow),
			OmittedUnsupported: int(omittedUnsupported),
			TimestampFrequency: uint64(frequency),
			CommandDuration:    time.Duration(uint64(commandDurationNS)),
			EventSpan:          profileEvent.StartOffset + profileEvent.Duration,
		}, nil
	}
	p := backend.RecorderProfile{
		Events:             make([]backend.RecorderProfileEvent, int(count)),
		OmittedMPS:         int(omittedMPS),
		OmittedOverflow:    int(omittedOverflow),
		OmittedUnsupported: int(omittedUnsupported),
		TimestampFrequency: uint64(frequency),
		CommandDuration:    time.Duration(uint64(commandDurationNS)),
	}
	nativeEvents := unsafe.Slice(events, int(count))
	if len(p.Events) > 1 {
		var tokenStorage *C.uintptr_t
		if rc := C.mtl_recorder_profile_label_tokens(r.handle, &tokenStorage); rc != 0 || tokenStorage == nil {
			return backend.RecorderProfile{}, fmt.Errorf("metal: Recorder profile labels unavailable (code %d)", int(rc))
		}
		fillRecorderProfileEvents(&p, nativeEvents, unsafe.Slice(tokenStorage, len(p.Events)))
	}
	return p, nil
}

// ProfileInto resolves a completed profiling recorder into dst, reusing dst.Events capacity and
// matching Go-owned label strings. Call it after Finish, or after Commit followed by Wait, and
// before Free. On error, dst is unchanged.
func (r *Recorder) ProfileInto(dst *backend.RecorderProfile) error {
	if dst == nil {
		return fmt.Errorf("metal: Recorder profile destination is nil")
	}
	if r == nil || r.handle == nil {
		return fmt.Errorf("metal: Recorder profile after Free")
	}
	view := C.mtl_recorder_profile_view(r.handle)
	if view.status != 0 {
		return fmt.Errorf("metal: Recorder profile unavailable (code %d)", int(view.status))
	}
	count := int(view.eventCount)
	if count < 0 || count > 0 && view.events == nil || count > 1 && view.labelTokens == nil {
		return fmt.Errorf("metal: Recorder profile returned invalid event storage")
	}

	events := dst.Events
	if cap(events) < count {
		events = make([]backend.RecorderProfileEvent, count)
	} else {
		events = events[:count]
	}
	p := backend.RecorderProfile{
		Events:             events,
		OmittedMPS:         int(view.omittedMPS),
		OmittedOverflow:    int(view.omittedOverflow),
		OmittedUnsupported: int(view.omittedUnsupported),
		TimestampFrequency: uint64(view.timestampFrequency),
		CommandDuration:    time.Duration(uint64(view.commandDurationNS)),
	}
	if count == 1 {
		event := view.events
		label := recorderProfileLabelView(&event.label[0])
		if p.Events[0].Label != label {
			label = strings.Clone(label)
		} else {
			label = p.Events[0].Label
		}
		p.Events[0] = backend.RecorderProfileEvent{
			Label:       label,
			StartOffset: time.Duration(uint64(event.startOffsetNS)),
			Ticks:       uint64(event.ticks),
			Duration:    time.Duration(uint64(event.durationNS)),
		}
		p.EventSpan = p.Events[0].StartOffset + p.Events[0].Duration
	} else if count > 1 {
		fillRecorderProfileEventsInto(&p, unsafe.Slice(view.events, count), unsafe.Slice(view.labelTokens, count))
	}
	*dst = p
	return nil
}

// Unary encodes o = f(op, x) over x's elements into the Recorder (no commit).
func (r *Recorder) Unary(x, o *DeviceBuffer, op int) error {
	if x.n != o.n {
		return fmt.Errorf("metal: Recorder unary size %d != %d", x.n, o.n)
	}
	rc := C.mtl_recorder_unary(r.handle, x.handle, o.handle, C.int(x.n), C.int(op), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder unary failed (%d)", int(rc))
	}
	return nil
}

// BiasGELU records O[i,j] = GELU(X[i,j]+B[j]) over exactly rows*n active f32 elements.
// X and O may alias; storage beyond the active prefix is left untouched.
func (r *Recorder) BiasGELU(x, b, o *DeviceBuffer, rows, n int) error {
	return r.biasGELU(x, b, o, rows, n, false)
}

func (r *Recorder) biasGELU(x, b, o *DeviceBuffer, rows, n int, approximate bool) error {
	if x == nil || b == nil || o == nil {
		return fmt.Errorf("metal: Recorder bias-gelu requires non-nil buffers")
	}
	if rows <= 0 || n <= 0 || rows > x.n/n || rows > o.n/n || b.n < n ||
		x.bytes != 4 || b.bytes != 4 || o.bytes != 4 {
		return fmt.Errorf("metal: Recorder bias-gelu shape mismatch: x=%d o=%d b=%d rows=%d n=%d", x.n, o.n, b.n, rows, n)
	}
	rc := C.mtl_recorder_bias_gelu(r.handle, x.handle, b.handle, o.handle,
		C.int(rows), C.int(n), boolToCInt(approximate), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder bias-gelu failed (%d)", int(rc))
	}
	return nil
}

// Blit records a copy between buffers with matching f32 or f16 elements.
// Source and destination offsets and the copy size must be four-byte aligned.
func (r *Recorder) Blit(src *DeviceBuffer, srcOff int, dst *DeviceBuffer, dstOff, n int) error {
	if src == nil || dst == nil || src.bytes != dst.bytes || (src.bytes != 4 && src.bytes != 2) {
		return fmt.Errorf("metal: Recorder blit requires matching f32 or f16 buffers")
	}
	if srcOff < 0 || dstOff < 0 || n <= 0 || srcOff > src.n || dstOff > dst.n || n > src.n-srcOff || n > dst.n-dstOff {
		return fmt.Errorf("metal: Recorder blit out of range: source offset %d/%d, destination offset %d/%d, count %d", srcOff, src.n, dstOff, dst.n, n)
	}
	srcByte, dstByte, size := srcOff*src.bytes, dstOff*src.bytes, n*src.bytes
	if (srcByte|dstByte|size)&3 != 0 {
		return fmt.Errorf("metal: Recorder blit requires four-byte alignment")
	}
	rc := C.mtl_recorder_blit(r.handle, src.handle, C.size_t(srcByte), dst.handle, C.size_t(dstByte), C.size_t(size))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder blit failed (%d)", int(rc))
	}
	return nil
}

// Copy2D records a strided rows×rowFloats sub-matrix copy: row r moves rowFloats elements
// from src[srcOff+r·srcStride:] to dst[dstOff+r·dstStride:] (all in f32 elements). This is
// the fused-QKV extraction primitive (§T613): after one combined QKV matmul the q/k/v parts
// are column bands of a wider matrix, and prefill needs them as contiguous rows (or written
// row-wise into the KV cache). rows=1 degenerates to Blit.
func (r *Recorder) Copy2D(src *DeviceBuffer, srcOff, srcStride int, dst *DeviceBuffer, dstOff, dstStride, rows, rowFloats int) error {
	if src.bytes != 4 || dst.bytes != 4 {
		return fmt.Errorf("metal: Recorder copy2d requires f32 buffers, got %d/%d-byte elements", src.bytes, dst.bytes)
	}
	if srcOff < 0 || dstOff < 0 || rows < 1 || rowFloats < 1 || srcStride < rowFloats || dstStride < rowFloats ||
		srcOff+(rows-1)*srcStride+rowFloats > src.n || dstOff+(rows-1)*dstStride+rowFloats > dst.n {
		return fmt.Errorf("metal: Recorder copy2d out of range: src off=%d stride=%d n=%d dst off=%d stride=%d n=%d rows=%d rowFloats=%d",
			srcOff, srcStride, src.n, dstOff, dstStride, dst.n, rows, rowFloats)
	}
	rc := C.mtl_recorder_copy2d(r.handle, src.handle, C.int(srcOff), C.int(srcStride),
		dst.handle, C.int(dstOff), C.int(dstStride), C.int(rows), C.int(rowFloats))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder copy2d failed (%d)", int(rc))
	}
	return nil
}

// CopyF32ToF16 records a contiguous f32-to-IEEE-binary16 conversion into dst.
// Conversion uses Metal's round-to-nearest-even half cast; offsets and n are in
// logical elements, not bytes.
func (r *Recorder) CopyF32ToF16(src *DeviceBuffer, srcOff int, dst *DeviceBuffer, dstOff, n int) error {
	return r.Copy2DF32ToF16(src, srcOff, n, dst, dstOff, n, 1, n)
}

// Copy2DF32ToF16 records a strided rows×rowFloats conversion. It is the fused-QKV
// prefill/decode cache append: no intermediate half tensor and no host round trip.
func (r *Recorder) Copy2DF32ToF16(src *DeviceBuffer, srcOff, srcStride int, dst *DeviceBuffer, dstOff, dstStride, rows, rowFloats int) error {
	if src.bytes != 4 || dst.bytes != 2 {
		return fmt.Errorf("metal: Recorder f32-to-f16 copy requires f32 source/f16 destination, got %d/%d-byte elements", src.bytes, dst.bytes)
	}
	if srcOff < 0 || dstOff < 0 || rows < 1 || rowFloats < 1 || srcStride < rowFloats || dstStride < rowFloats ||
		srcOff+(rows-1)*srcStride+rowFloats > src.n || dstOff+(rows-1)*dstStride+rowFloats > dst.n {
		return fmt.Errorf("metal: Recorder f32-to-f16 copy out of range: src off=%d stride=%d n=%d dst off=%d stride=%d n=%d rows=%d rowFloats=%d",
			srcOff, srcStride, src.n, dstOff, dstStride, dst.n, rows, rowFloats)
	}
	rc := C.mtl_recorder_f32_to_f16_2d(r.handle, src.handle, C.int(srcOff), C.int(srcStride),
		dst.handle, C.int(dstOff), C.int(dstStride), C.int(rows), C.int(rowFloats))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder f32-to-f16 copy failed (%d)", int(rc))
	}
	return nil
}

// Copy2DF32ToF16Pair converts K and V row bands into their two half caches in one dispatch. KV
// append always has matched geometry, so a paired vectorized kernel removes one encoder/dispatch per
// layer without coupling cache storage to tensor dtypes.
func (r *Recorder) Copy2DF32ToF16Pair(
	kSrc *DeviceBuffer, kSrcOff, kSrcStride int,
	vSrc *DeviceBuffer, vSrcOff, vSrcStride int,
	kDst *DeviceBuffer, kDstOff, kDstStride int,
	vDst *DeviceBuffer, vDstOff, vDstStride int,
	rows, rowFloats int,
) error {
	if kSrc.bytes != 4 || vSrc.bytes != 4 || kDst.bytes != 2 || vDst.bytes != 2 {
		return fmt.Errorf("metal: Recorder paired f32-to-f16 copy requires f32/f32 sources and f16/f16 destinations, got %d/%d/%d/%d-byte elements",
			kSrc.bytes, vSrc.bytes, kDst.bytes, vDst.bytes)
	}
	valid := func(off, stride, n int) bool {
		return off >= 0 && stride >= rowFloats && off+(rows-1)*stride+rowFloats <= n
	}
	if rows < 1 || rowFloats < 1 ||
		!valid(kSrcOff, kSrcStride, kSrc.n) || !valid(vSrcOff, vSrcStride, vSrc.n) ||
		!valid(kDstOff, kDstStride, kDst.n) || !valid(vDstOff, vDstStride, vDst.n) {
		return fmt.Errorf("metal: Recorder paired f32-to-f16 copy out of range: rows=%d cols=%d K src/dst=%d/%d V src/dst=%d/%d",
			rows, rowFloats, kSrc.n, kDst.n, vSrc.n, vDst.n)
	}
	rc := C.mtl_recorder_f32_to_f16_kv_2d(
		r.handle,
		kSrc.handle, C.int(kSrcOff), C.int(kSrcStride),
		vSrc.handle, C.int(vSrcOff), C.int(vSrcStride),
		kDst.handle, C.int(kDstOff), C.int(kDstStride),
		vDst.handle, C.int(vDstOff), C.int(vDstStride),
		C.int(rows), C.int(rowFloats), r.takeBarrier(),
	)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder paired f32-to-f16 copy failed (%d)", int(rc))
	}
	return nil
}

// SetRoPEF16KVAppend selects the one-dispatch RoPE plus binary16 cache append path (enabled by
// default) and returns the previous setting. It is an A/B measurement hook; ineligible decoder
// routes never call the fused boundary regardless of this setting.
func SetRoPEF16KVAppend(on bool) bool {
	return C.mtl_rope_f16kv_append_set(boolToCInt(on)) == 1
}

// RoPEF16KVAppend rotates one contiguous Q/K row in place and appends the rotated K plus V row to
// binary16 caches. It supports full-RoPE heads with 64, 96, 128, or 256 features.
func (r *Recorder) RoPEF16KVAppend(
	q, k, v, inv, kCache, vCache *DeviceBuffer,
	headsQ, headsK, hd, half, pos, cacheOff int, posDiv float32, interleaved bool,
) error {
	if q.bytes != 4 || k.bytes != 4 || v.bytes != 4 || inv.bytes != 4 ||
		kCache.bytes != 2 || vCache.bytes != 2 {
		return fmt.Errorf("metal: Recorder RoPE/f16-KV append requires f32 Q/K/V/inv and f16 caches, got %d/%d/%d/%d/%d/%d-byte elements",
			q.bytes, k.bytes, v.bytes, inv.bytes, kCache.bytes, vCache.bytes)
	}
	qDim, kvDim := headsQ*hd, headsK*hd
	if headsQ < 1 || headsK < 1 || headsQ%headsK != 0 || !compactKVHead(hd) || half != hd/2 ||
		pos < 0 || cacheOff < 0 || posDiv == 0 || q.n < qDim || k.n < kvDim || v.n < kvDim ||
		inv.n < half || kCache.n < cacheOff+kvDim || vCache.n < cacheOff+kvDim {
		return fmt.Errorf("metal: Recorder RoPE/f16-KV append shape mismatch: q/k/v=%d/%d/%d inv=%d caches=%d/%d heads=%d/%d hd=%d half=%d pos=%d off=%d",
			q.n, k.n, v.n, inv.n, kCache.n, vCache.n, headsQ, headsK, hd, half, pos, cacheOff)
	}
	rc := C.mtl_recorder_rope_f16kv_append(
		r.handle, q.handle, k.handle, v.handle, inv.handle, kCache.handle, vCache.handle,
		C.int(headsQ), C.int(headsK), C.int(hd), C.int(half), C.int(pos), C.int(cacheOff), C.float(posDiv), boolToCInt(interleaved), r.takeBarrier(),
	)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder RoPE/f16-KV append failed (%d)", int(rc))
	}
	return nil
}

// RoPEPairF16KVAppend is RoPEF16KVAppend for one grouped QKV projection row. Q and K remain
// rotated in place at their band offsets; the K/V bands also land directly in binary16 cache.
func (r *Recorder) RoPEPairF16KVAppend(
	qkv, inv, kCache, vCache *DeviceBuffer,
	stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	if qkv.bytes != 4 || inv.bytes != 4 || kCache.bytes != 2 || vCache.bytes != 2 {
		return fmt.Errorf("metal: Recorder grouped RoPE/f16-KV append requires f32 QKV/inv and f16 caches, got %d/%d/%d/%d-byte elements",
			qkv.bytes, inv.bytes, kCache.bytes, vCache.bytes)
	}
	qDim, kvDim := headsQ*hd, headsK*hd
	if stride < 1 || headsQ < 1 || headsK < 1 || headsQ%headsK != 0 || !compactKVHead(hd) ||
		half != hd/2 || vDim != kvDim || offQ < 0 || offK < 0 || vOff < 0 || pos < 0 ||
		cacheOff < 0 || posDiv == 0 || qkv.n < stride || inv.n < half ||
		offQ+qDim > stride || offK+kvDim > stride || vOff+vDim > stride ||
		kCache.n < cacheOff+kvDim || vCache.n < cacheOff+vDim {
		return fmt.Errorf("metal: Recorder grouped RoPE/f16-KV append shape mismatch: qkv=%d stride=%d inv=%d caches=%d/%d heads=%d/%d offsets=%d/%d/%d dims=%d/%d hd=%d half=%d pos=%d cacheOff=%d",
			qkv.n, stride, inv.n, kCache.n, vCache.n, headsQ, headsK, offQ, offK, vOff, qDim, kvDim, hd, half, pos, cacheOff)
	}
	rc := C.mtl_recorder_rope_pair_f16kv_append(
		r.handle, qkv.handle, inv.handle, kCache.handle, vCache.handle,
		C.int(stride), C.int(headsQ), C.int(offQ), C.int(headsK), C.int(offK),
		C.int(hd), C.int(half), C.int(vOff), C.int(vDim), C.int(pos), C.int(cacheOff), C.float(posDiv), r.takeBarrier(),
	)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder grouped RoPE/f16-KV append failed (%d)", int(rc))
	}
	return nil
}

// Binary records O = a (op) b over n elements into the command buffer over device buffers
// (op 0=add, 1=sub, 2=mul, 3=div, 4=max, 5=min).
// BinaryN is Binary bounded to the FIRST n elements. Decoder buffers are allocated for the whole
// context, so an unbounded elementwise op over one decoded row touches ctx x width elements instead
// of width — at ctx=1024 that is a factor of 1024 in memory traffic, and it dominated decode
// (§ the 22-layer profile: 46.8 adds/token over 2,097,152 elements each). Every other recorded op
// already takes a row count; this gives Binary the same.
func (r *Recorder) BinaryN(a, b, o *DeviceBuffer, op, n int) error {
	if n < 0 || n > a.n || n > b.n || n > o.n {
		return fmt.Errorf("metal: Recorder binaryN n=%d out of range (a=%d b=%d o=%d)", n, a.n, b.n, o.n)
	}
	if n == 0 {
		return nil
	}
	rc := C.mtl_recorder_binary(r.handle, a.handle, b.handle, o.handle, C.int(n), C.int(op), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder binaryN failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) Binary(a, b, o *DeviceBuffer, op int) error {
	if a.n != o.n || b.n != o.n {
		return fmt.Errorf("metal: Recorder binary size %d/%d != %d", a.n, b.n, o.n)
	}
	rc := C.mtl_recorder_binary(r.handle, a.handle, b.handle, o.handle, C.int(o.n), C.int(op), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder binary failed (%d)", int(rc))
	}
	return nil
}

// MatMul records C = A·B over device-resident float32 matrices.
// C must be distinct from both inputs.
func (r *Recorder) MatMul(a, b, c *DeviceBuffer, m, k, n int) error {
	return r.matmulRec(a, b, c, m, k, n, n, 0, 0)
}

// MatMulAcc records C += A·B — the residual-add epilogue (§T613): a projection
// whose result feeds an elementwise add (the transformer residual stream) lands directly in
// the running sum, saving the separate add dispatch. C must hold valid input values.
func (r *Recorder) MatMulAcc(a, b, c *DeviceBuffer, m, k, n int) error {
	return r.matmulRec(a, b, c, m, k, n, n, 0, 1)
}

// maskedF32Projection applies a per-row scale to each projected output.
func (r *Recorder) maskedF32Projection(x *DeviceBuffer, weight gpudecode.Weight, mask, out *DeviceBuffer, rows int) (bool, error) {
	w, ok := projectionStorage(weight)
	if !ok || w.handle == nil || w.qt != 0 || w.k <= 0 || w.n <= 0 {
		return false, errors.New("metal: masked projection requires resident float32 weights")
	}
	if r == nil || r.handle == nil || rows < 1 || max(rows, w.k, w.n) > math.MaxInt32 {
		return false, errors.New("metal: invalid masked projection recorder or shape")
	}
	for _, operand := range [...]struct {
		b     *DeviceBuffer
		width int
	}{{x, w.k}, {mask, w.n}, {out, w.n}} {
		b := operand.b
		if b == nil || b.handle == nil || b.bytes != 4 || b.n/rows < operand.width {
			return false, errors.New("metal: masked projection requires live float32 buffers matching its shape")
		}
	}
	if out.handle == x.handle || out.handle == mask.handle || out.handle == w.handle {
		return false, errors.New("metal: masked projection destination aliases an operand")
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_masked_f32_projection(r.handle, x.handle, w.handle, w.offset, mask.handle, out.handle,
		C.int(rows), C.int(w.k), C.int(w.n), barrier)
	runtime.KeepAlive(weight)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: masked projection failed (%d)", int(rc))
	}
	return true, nil
}

// MatMulStridedB records C = A·B where B is an N-column band beginning at bOffset
// inside rows of bStride elements. The projection reads the original weights in place.
func (r *Recorder) MatMulStridedB(a, b, c *DeviceBuffer, m, k, n, bStride, bOffset int) error {
	return r.matmulRec(a, b, c, m, k, n, bStride, bOffset, 0)
}

func (r *Recorder) matmulRec(a, b, c *DeviceBuffer, m, k, n, stride, offset, accumulate int) error {
	if err := r.validateMatMul(a, b, c, m, k, n, stride, offset); err != nil {
		return err
	}
	rc := C.mtl_recorder_matmul(r.handle, a.handle, b.handle, c.handle, C.int(m), C.int(k), C.int(n), C.int(stride), C.int(offset), C.int(accumulate))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder matmul failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) validateMatMul(a, b, c *DeviceBuffer, m, k, n, stride, offset int) error {
	if r == nil || r.handle == nil || a == nil || b == nil || c == nil ||
		a.handle == nil || b.handle == nil || c.handle == nil {
		return errors.New("metal: matmul requires a live recorder and three live buffers")
	}
	if a.bytes != 4 || b.bytes != 4 || c.bytes != 4 || c.handle == a.handle || c.handle == b.handle {
		return errors.New("metal: matmul requires float32 buffers and a distinct result")
	}
	if m <= 0 || k <= 0 || n <= 0 || stride < n || offset < 0 || offset > stride-n ||
		max(m, k, stride) > math.MaxInt32 || m > a.n/k || m > c.n/n ||
		b.n < offset+n || (b.n-offset-n)/stride < k-1 {
		return fmt.Errorf("metal: matmul shape mismatch for [%d,%d] x [%d,%d], stride %d, offset %d", m, k, k, n, stride, offset)
	}
	return nil
}

// RMSNorm records O = rmsnorm(X)·gamma into the command buffer over device buffers.
// x, o are rows×dim; g is the dim-length gamma weight.
func (r *Recorder) RMSNorm(x, g, o *DeviceBuffer, rows, dim int, eps float32) error {
	if x.n < rows*dim || o.n < rows*dim || g.n < dim {
		return fmt.Errorf("metal: Recorder rmsnorm shape mismatch: x=%d o=%d (want %d) g=%d (want %d)", x.n, o.n, rows*dim, g.n, dim)
	}
	rc := C.mtl_recorder_rmsnorm(r.handle, x.handle, g.handle, o.handle, C.int(rows), C.int(dim), C.float(eps), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder rmsnorm failed (%d)", int(rc))
	}
	return nil
}

// ResidualRMSNorm adds update into residual and normalizes it into out.
// It returns false for shapes without a fused Metal kernel.
func (r *Recorder) ResidualRMSNorm(residual, update, gain, out *DeviceBuffer, rows, dim int, eps float32) (bool, error) {
	if r == nil || r.handle == nil || rows < 1 || dim < 1 || rows > math.MaxInt32/dim {
		return false, errors.New("metal: invalid residual RMSNorm shape")
	}
	size := rows * dim
	for _, operand := range [...]struct {
		buffer  *DeviceBuffer
		minimum int
	}{{residual, size}, {update, size}, {gain, dim}, {out, size}} {
		b := operand.buffer
		if b == nil || b.handle == nil || b.bytes != 4 || b.n < operand.minimum {
			return false, errors.New("metal: residual RMSNorm requires live float32 buffers matching its shape")
		}
	}
	if residual.handle == out.handle || residual.handle == update.handle || residual.handle == gain.handle ||
		out.handle == gain.handle || out.handle == update.handle {
		return false, errors.New("metal: residual RMSNorm buffers overlap")
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_residual_rmsnorm(r.handle, residual.handle, update.handle, gain.handle, out.handle,
		C.int(rows), C.int(dim), C.float(eps), barrier)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: residual RMSNorm failed (%d)", int(rc))
	}
	return true, nil
}

// RMSNormProjection normalizes one row and projects it with a resident weight.
// The normalized output can also feed sibling projections. Unsupported shapes
// return false before recording any work.
func (r *Recorder) RMSNormProjection(x, gain *DeviceBuffer, weight gpudecode.Weight, normalized, out *DeviceBuffer, eps float32) (bool, error) {
	var inputs, outputs int
	var handle unsafe.Pointer
	var offset C.size_t
	switch w := weight.(type) {
	case *ResidentQWeight:
		if w == nil || w.qt != qtQ8_0 {
			return false, nil
		}
		handle = w.handle
		inputs, outputs = w.k, w.n
	case *mappedDecodeWeight:
		if w == nil || w.qt != qtQ8_0 {
			return false, nil
		}
		handle, offset = w.handle, w.offset
		inputs, outputs = w.k, w.n
	default:
		return false, nil
	}
	if (inputs != 4096 || outputs != 64) && (inputs != 5120 || outputs != 96) {
		return false, nil
	}
	if r == nil || r.handle == nil || handle == nil {
		return false, errors.New("metal: RMSNorm projection requires a live recorder and weight")
	}
	buffers := [...]struct {
		b *DeviceBuffer
		n int
	}{{x, inputs}, {gain, inputs}, {normalized, inputs}, {out, outputs}}
	for _, b := range buffers {
		if b.b == nil || b.b.handle == nil || b.b.bytes != 4 || b.b.n < b.n {
			return false, errors.New("metal: RMSNorm projection requires live float32 row buffers")
		}
	}
	if normalized.handle == x.handle || normalized.handle == gain.handle ||
		out.handle == x.handle || out.handle == gain.handle || out.handle == normalized.handle {
		return false, errors.New("metal: RMSNorm projection input and output buffers overlap")
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_rmsnorm_q8_project(r.handle, x.handle, gain.handle, handle, offset,
		normalized.handle, out.handle, C.int(inputs), C.int(outputs), C.float(eps), barrier)
	runtime.KeepAlive(weight)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: RMSNorm projection failed (%d)", int(rc))
	}
	return true, nil
}

// QKHeadNorm normalizes query and key heads in place before rotary embedding.
// Strides and the key offset are measured in float32 elements.
func (r *Recorder) QKHeadNorm(q, k, qGain, kGain *DeviceBuffer, seq, strideQ, strideK, offsetK, headsQ, headsK, dim int, qEps, kEps float32) error {
	if r == nil || r.handle == nil || q == nil || k == nil || qGain == nil || kGain == nil ||
		q.handle == nil || k.handle == nil || qGain.handle == nil || kGain.handle == nil ||
		q.bytes != 4 || k.bytes != 4 || qGain.bytes != 4 || kGain.bytes != 4 || seq < 1 || dim < 1 || headsQ < 1 || headsK < 1 ||
		offsetK < 0 || offsetK > strideK || headsQ > strideQ/dim || headsK > (strideK-offsetK)/dim ||
		max(strideQ, strideK) > math.MaxInt32 || seq > math.MaxInt32/max(strideQ, strideK) ||
		q.n/seq < strideQ || k.n/seq < strideK || qGain.n < dim || kGain.n < dim ||
		q.handle == qGain.handle || q.handle == kGain.handle || k.handle == qGain.handle || k.handle == kGain.handle ||
		(q.handle == k.handle && (strideQ != strideK || offsetK < headsQ*dim)) {
		return errors.New("metal: invalid QK head norm shape or buffer")
	}
	rc := C.mtl_recorder_qk_head_norm(r.handle, q.handle, k.handle, qGain.handle, kGain.handle, C.int(seq),
		C.int(strideQ), C.int(strideK), C.int(offsetK), C.int(headsQ), C.int(headsK), C.int(dim), C.float(qEps), C.float(kEps), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder QK head norm failed (%d)", int(rc))
	}
	return nil
}

// flashattn records O = flash-attention(Q,K,V) into the command buffer over device buffers.
// q, o are [seq,dm]; k, v are [seq,kvHeads*dk]. causal!=0 masks future positions.
func (r *Recorder) flashattn(q, k, v, o *DeviceBuffer, seq, dm, heads, dk, causal, kvHeads int, scale float32) error {
	if q.n != seq*dm || o.n != seq*dm || k.n != seq*kvHeads*dk || v.n != seq*kvHeads*dk {
		return fmt.Errorf("metal: Recorder flashattn shape mismatch: q=%d o=%d (want %d) k=%d v=%d (want %d)", q.n, o.n, seq*dm, k.n, v.n, seq*kvHeads*dk)
	}
	rc := C.mtl_recorder_flashattn(r.handle, q.handle, k.handle, v.handle, o.handle,
		C.int(seq), C.int(dm), C.int(heads), C.int(dk), C.int(causal), C.int(kvHeads), C.float(scale))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder flashattn failed (%d)", int(rc))
	}
	return nil
}

// MHA records O = attention(Q,K,V) into the command buffer over device buffers, with
// separate query/key lengths — the decode-against-KV-cache shape (sq=1 query row, sk=cache
// length). q, o are [sq,dm]; k, v are [sk,kvHeads*dk]. causal!=0 masks future positions,
// window>0 limits attention to the last `window` keys.
func (r *Recorder) MHA(q, k, v, o *DeviceBuffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return r.MHAAt(q, k, v, o, 0, sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}

// MHAAt is MHA with the query rows starting at float-element offset qOff into q — the
// fused-QKV view (§T613): after ONE combined QKV matmul the query part is a sub-range of
// the wider qkv buffer. o still receives its sq×dm rows from offset 0.
func (r *Recorder) MHAAt(q, k, v, o *DeviceBuffer, qOff, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return r.mhaWithOffsets(q, k, v, o, qOff, 0, 0, sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}

func (r *Recorder) mhaWithOffsets(q, k, v, o *DeviceBuffer, qOff, kvOff, outOff, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	// The float32 kernels hold one head's accumulators in a 128-entry
	// per-thread array.
	if dk < 1 || dk > 128 {
		return fmt.Errorf("metal: Recorder mha supports head widths 1-128, got %d", dk)
	}
	if q.bytes != 4 || k.bytes != 4 || v.bytes != 4 || o.bytes != 4 {
		return fmt.Errorf("metal: Recorder mha requires f32 q/k/v/o buffers, got %d/%d/%d/%d-byte elements", q.bytes, k.bytes, v.bytes, o.bytes)
	}
	// k,v may be an over-allocated KV cache; the kernel reads only the first sk rows, so
	// require they are AT LEAST sk*kvHeads*dk (not exactly).
	if qOff < 0 || kvOff < 0 || outOff < 0 || q.n < qOff+sq*dm || o.n < outOff+sq*dm || k.n < kvOff+sk*kvHeads*dk || v.n < kvOff+sk*kvHeads*dk {
		return fmt.Errorf("metal: Recorder mha shape mismatch: q=%d(off %d) o=%d (want %d) k=%d v=%d (need >=%d)", q.n, qOff, o.n, sq*dm, k.n, v.n, sk*kvHeads*dk)
	}
	rc := C.mtl_recorder_mha(r.handle, q.handle, k.handle, v.handle, o.handle,
		C.int(sq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk), C.int(causal), C.int(window), C.float(scale), C.int(qOff), C.int(kvOff), C.int(outOff), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder mha failed (%d)", int(rc))
	}
	return nil
}

// MHARect records float32 attention with separate query/key and value head widths.
// The key and value buffers can use float32 or binary16 storage.
func (r *Recorder) MHARect(q, k, v, out *DeviceBuffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error {
	return r.mhaRect(q, k, v, out, sq, sk, heads, kvHeads, dqk, dv, 0, causal, window, scale, false)
}

func (r *Recorder) mhaRect(q, k, v, out *DeviceBuffer, sq, sk, heads, kvHeads, dqk, dv, valueStride, causal, window int, scale float32, symmetric bool) error {
	if r == nil || r.handle == nil {
		return fmt.Errorf("metal: rectangular attention requires a live recorder")
	}
	for _, b := range [...]*DeviceBuffer{q, k, v, out} {
		if b == nil || b.handle == nil {
			return fmt.Errorf("metal: rectangular attention requires live buffers")
		}
	}
	if q.bytes != 4 || out.bytes != 4 || k.bytes != v.bytes || (k.bytes != 4 && k.bytes != 2) {
		return fmt.Errorf("metal: rectangular attention needs f32 queries and output and matching f32 or f16 KV storage")
	}
	if sq < 1 || sk < 1 || heads < 1 || kvHeads < 1 || dqk < 1 || dv < 1 ||
		heads%kvHeads != 0 || (causal != 0 && sq > sk) || window < 0 ||
		max(sq, sk, heads, kvHeads, dqk, dv, window) > math.MaxInt32 {
		return fmt.Errorf("metal: invalid rectangular attention geometry")
	}
	if kvHeads > math.MaxInt32/dv {
		return fmt.Errorf("metal: rectangular attention value row is too wide")
	}
	if valueStride == 0 {
		valueStride = kvHeads * dv
	}
	if valueStride < kvHeads*dv || valueStride > math.MaxInt32 {
		return fmt.Errorf("metal: invalid rectangular attention value stride")
	}
	if q.n/sq/heads < dqk || k.n/sk/kvHeads < dqk || v.n/sk < valueStride || out.n/sq/heads < dv {
		return fmt.Errorf("metal: rectangular attention buffers are too small")
	}
	rc := C.mtl_recorder_mha_rect(r.handle, q.handle, k.handle, v.handle, out.handle,
		C.int(sq), C.int(sk), C.int(heads), C.int(kvHeads), C.int(dqk), C.int(dv), C.int(valueStride),
		boolToCInt(causal != 0), C.int(window), boolToCInt(symmetric), C.float(scale), boolToCInt(k.bytes == 2), r.takeBarrier())
	runtime.KeepAlive([...]*DeviceBuffer{q, k, v, out})
	if rc != 0 {
		return fmt.Errorf("metal: Recorder rectangular attention failed (%d)", int(rc))
	}
	return nil
}

// MHAF16KV records f32 Q × f16 K/V attention with f32 accumulation and output.
// It supports unwindowed attention with 64, 96, 128, or 256 features per head.
func (r *Recorder) MHAF16KV(q, k, v, o *DeviceBuffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return r.MHAF16KVAt(q, k, v, o, 0, sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}

func (r *Recorder) recordBatchedAttentionF16KV(q, k, v, inv, kc, vc, out *DeviceBuffer, states []uint32,
	heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	rows := len(states) / 2
	if r == nil || r.handle == nil || len(states)%2 != 0 || rows < 1 || rows > 512 || window < 0 || window > math.MaxInt32 ||
		!compactKVHead(dk) || rotaryDim < 2 || rotaryDim > dk || rotaryDim%2 != 0 || kvHeads < 1 || heads < 1 || heads > math.MaxInt32/dk || heads%kvHeads != 0 {
		return errors.New("metal: invalid batched attention geometry")
	}
	qDim, kvDim := heads*dk, kvHeads*dk
	for _, b := range []*DeviceBuffer{q, k, v, inv, out} {
		if b == nil || b.handle == nil || b.bytes != 4 {
			return errors.New("metal: batched attention requires live float32 projection buffers")
		}
	}
	for _, b := range []*DeviceBuffer{kc, vc} {
		if b == nil || b.handle == nil || b.bytes != 2 {
			return errors.New("metal: batched attention requires live float16 KV buffers")
		}
	}
	if qStride < qDim || qStride > math.MaxInt32 || kvStride < kvDim || kvStride > math.MaxInt32 ||
		kOff < 0 || kOff > kvStride-kvDim || vOff < 0 || vOff > kvStride-kvDim ||
		q.n/rows < qStride || k.n/rows < kvStride || v.n/rows < kvStride || out.n/rows < qDim || inv.n < rotaryDim/2 {
		return errors.New("metal: invalid batched attention buffers")
	}
	maxKeys := 0
	for i := range rows {
		base, keys := int(states[2*i]), int(states[2*i+1])+1
		if base > min(kc.n, vc.n) || keys > (min(kc.n, vc.n)-base)/kvDim {
			return errors.New("metal: batched attention sequence exceeds cache")
		}
		maxKeys = max(maxKeys, keys)
	}
	rc := C.mtl_recorder_dense_batch_attn(r.handle, q.handle, k.handle, v.handle, inv.handle, kc.handle, vc.handle, out.handle,
		(*C.uint32_t)(unsafe.Pointer(&states[0])), C.int(rows), C.int(maxKeys), C.int(heads), C.int(kvHeads), C.int(dk), C.int(rotaryDim),
		C.int(qStride), C.int(kvStride), C.int(kvStride), C.int(kOff), C.int(vOff), C.int(window), C.float(posDiv), C.float(scale), C.float(rotaryGain),
		boolToCInt(interleaved), boolToCInt(tiledPrefill), r.takeBarrier())
	runtime.KeepAlive([...]*DeviceBuffer{q, k, v, inv, kc, vc, out})
	if rc != 0 {
		return fmt.Errorf("metal: batched f16 attention failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) ropeInterleavedQK(q, k, inv *DeviceBuffer, start, rows, heads, kvHeads, dk, pos int, posDiv float32) error {
	if r == nil || r.handle == nil || rows < 1 || start < 0 || start > math.MaxInt32-rows || pos < 0 || pos > math.MaxInt32-rows ||
		dk < 2 || dk%2 != 0 || heads < 1 || heads > math.MaxInt32/dk || kvHeads < 1 || heads%kvHeads != 0 {
		return errors.New("metal: invalid interleaved rotary geometry")
	}
	for _, b := range []*DeviceBuffer{q, k, inv} {
		if b == nil || b.handle == nil || b.bytes != 4 {
			return errors.New("metal: interleaved rotary requires live float32 buffers")
		}
	}
	if q.n/(start+rows) < heads*dk || k.n/(start+rows) < kvHeads*dk || inv.n < dk/2 {
		return errors.New("metal: invalid interleaved rotary buffers")
	}
	rc := C.mtl_recorder_rope_interleaved_qk(r.handle, q.handle, k.handle, inv.handle, C.int(rows), C.int(heads),
		C.int(kvHeads), C.int(dk), C.int(pos), C.int(start*heads*dk), C.int(start*kvHeads*dk), C.float(posDiv), r.takeBarrier())
	runtime.KeepAlive([3]*DeviceBuffer{q, k, inv})
	if rc != 0 {
		return fmt.Errorf("metal: interleaved rotary failed (%d)", int(rc))
	}
	return nil
}

// MHAF16KVAt is MHAF16KV with q starting at logical f32 offset qOff.
func (r *Recorder) MHAF16KVAt(q, k, v, o *DeviceBuffer, qOff, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return r.mhaF16KV(q, k, v, o, qOff, 0, 0, sq, sk, dm, heads, kvHeads, dk, causal, window, scale, false)
}

// FastCachedAttentionF16KV records causal attention against a binary16 KV
// cache. On eligible M2 prompt appends it uses a tiled float32 softmax
// whose reduction order can change the output logits.
// Other shapes and devices use the ordinary MHAF16KV path.
func (r *Recorder) FastCachedAttentionF16KV(q, k, v, o *DeviceBuffer, sq, sk, heads, kvHeads, dk int, scale float32) error {
	if !compactKVHead(dk) || heads <= 0 || heads > math.MaxInt32/dk {
		return errors.New("metal: invalid f16 KV head shape")
	}
	return r.mhaF16KV(q, k, v, o, 0, 0, 0, sq, sk, dk*heads, heads, kvHeads, dk, 1, 0, scale, true)
}

func (r *Recorder) mhaF16KV(q, k, v, o *DeviceBuffer, qOff, kvOff, oOff, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32, fastCached bool) error {
	if r == nil || r.handle == nil || q == nil || k == nil || v == nil || o == nil ||
		q.handle == nil || k.handle == nil || v.handle == nil || o.handle == nil {
		return errors.New("metal: f16 KV attention requires a live recorder and four live buffers")
	}
	if q.bytes != 4 || k.bytes != 2 || v.bytes != 2 || o.bytes != 4 {
		return fmt.Errorf("metal: Recorder f16-KV mha requires f32/f16/f16/f32 buffers, got %d/%d/%d/%d-byte elements", q.bytes, k.bytes, v.bytes, o.bytes)
	}
	if !compactKVHead(dk) || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("metal: invalid f16 KV head width %d or sliding window %d", dk, window)
	}
	if sq < 1 || sk < 1 || heads < 1 || heads > math.MaxInt32/dk || dm != heads*dk || kvHeads < 1 || heads%kvHeads != 0 ||
		qOff < 0 || qOff > q.n || qOff > math.MaxInt32 || sq > math.MaxInt32 || sk > math.MaxInt32 ||
		kvOff < 0 || kvOff > math.MaxInt32 || kvOff > min(k.n, v.n) ||
		(q.n-qOff)/sq < dm || oOff < 0 || oOff > min(math.MaxInt32, o.n) || (o.n-oOff)/sq < dm || (k.n-kvOff)/sk < kvHeads*dk || (v.n-kvOff)/sk < kvHeads*dk {
		return fmt.Errorf("metal: Recorder f16-KV mha shape mismatch: q=%d(off %d) o=%d (want %d) k=%d v=%d (need >=%d), dm=%d heads=%d kvHeads=%d dk=%d",
			q.n, qOff, o.n, sq*dm, k.n, v.n, sk*kvHeads*dk, dm, heads, kvHeads, dk)
	}
	rc := C.mtl_recorder_mha_f16kv(r.handle, q.handle, k.handle, v.handle, o.handle,
		C.int(sq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(dk), C.int(causal), C.int(window), C.float(scale), C.int(qOff), C.int(kvOff), C.int(oOff), r.takeBarrier(), boolToCInt(fastCached))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder f16-KV mha failed (%d)", int(rc))
	}
	return nil
}

// RoPE records O = RoPE(Q) into the command buffer over device buffers. q, o are [seq,width];
// inv holds `half` inverse frequencies. posOffset is the query's absolute start position
// (= KV-cache length at a decode step, so the new token rotates by its true position).
func (r *Recorder) RoPE(q, inv, o *DeviceBuffer, seq, width, heads, hd, half, posOffset int, posDiv float32) error {
	return r.RoPEAt(q, inv, o, 0, seq, width, heads, hd, half, posOffset, posDiv)
}

// RoPEAt is RoPE with q AND o addressed from float-element offset `off` — the fused-QKV
// view (§T613): the query/key sub-rows of a combined qkv buffer rotate in place without a
// copy. Both reads and writes shift by off; everything else matches RoPE.
func (r *Recorder) RoPEAt(q, inv, o *DeviceBuffer, off, seq, width, heads, hd, half, posOffset int, posDiv float32) error {
	if off < 0 || seq < 1 || width < 1 || heads < 1 || hd < 1 ||
		half < 1 || half > hd/2 ||
		max(off, width, hd) > math.MaxInt32 || seq > math.MaxInt32/heads/half {
		return fmt.Errorf("metal: Recorder rope invalid geometry")
	}
	span := int64(heads-1)*int64(hd) + 2*int64(half)
	touched := int64(seq-1)*int64(width) + span
	if span > int64(width) || touched > math.MaxInt32 {
		return fmt.Errorf("metal: Recorder rope invalid row span")
	}
	end := int64(off) + touched
	if end > int64(q.n) || end > int64(o.n) || inv.n < half {
		return fmt.Errorf("metal: Recorder rope shape mismatch: q=%d o=%d (need %d at off %d) inv=%d (want %d)", q.n, o.n, end, off, inv.n, half)
	}
	rc := C.mtl_recorder_rope(r.handle, q.handle, inv.handle, o.handle,
		C.int(seq), C.int(width), C.int(heads), C.int(hd), C.int(half), C.int(posOffset), C.float(posDiv), C.int(off), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder rope failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) prepareMLACache(q, compressed, kv, inv, kCache, vCache *DeviceBuffer,
	rows, heads, nope, rope, value, rank, pos int, posDiv float32,
) error {
	buffers := [...]*DeviceBuffer{q, compressed, kv, inv, kCache, vCache}
	if err := r.checkMLABuffers(buffers[:]); err != nil {
		return err
	}
	if rows < 1 || heads < 1 || nope < 1 || rope < 2 || rope%2 != 0 || value < 1 || rank < 1 ||
		pos < 0 || pos > math.MaxInt32-rows || max(heads, nope, rope, value, rank) > math.MaxInt32 ||
		!(posDiv > 0) || math.IsInf(float64(posDiv), 0) {
		return fmt.Errorf("metal: invalid MLA cache geometry")
	}
	cacheRows := pos + rows
	if q.n/rows/heads < nope+rope || compressed.n/rows < rank+rope || kv.n/rows/heads < nope+value ||
		inv.n < rope/2 || kCache.n/cacheRows/heads < nope+rope || vCache.n/cacheRows/heads < value {
		return fmt.Errorf("metal: MLA cache buffers are too small")
	}

	rc := C.mtl_recorder_prepare_mla_cache(r.handle, q.handle, compressed.handle, kv.handle, inv.handle,
		kCache.handle, vCache.handle, C.int(rows), C.int(heads), C.int(nope), C.int(rope),
		C.int(value), C.int(rank), C.int(pos), C.float(posDiv), r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: MLA cache preparation failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) prepareMLALatents(q, compressed, latent, weights, inv, queries, cache *DeviceBuffer,
	rows, heads, nope, rope, rank, pos int, posDiv float32,
) error {
	buffers := [...]*DeviceBuffer{q, compressed, latent, weights, inv, queries, cache}
	if err := r.checkMLABuffers(buffers[:6]); err != nil {
		return err
	}
	if cache == nil || cache.handle == nil || (cache.bytes != 4 && cache.bytes != 2) {
		return fmt.Errorf("metal: MLA requires live f32 or f16 cache storage")
	}
	if rows < 1 || heads < 1 || nope < 1 || rope < 2 || rope%2 != 0 || rank < 1 || pos < 0 ||
		pos > math.MaxInt32-rows || max(heads, nope, rope, rank) > math.MaxInt32 ||
		!(posDiv > 0) || math.IsInf(float64(posDiv), 0) {
		return fmt.Errorf("metal: invalid MLA latent geometry")
	}
	stride := rank + rope
	if q.n/rows/heads < nope+rope || compressed.n/rows < stride || latent.n/rows < rank ||
		weights.n/heads/nope < rank || inv.n < rope/2 || queries.n/rows/heads < stride || cache.n/(pos+rows) < stride {
		return fmt.Errorf("metal: MLA latent buffers are too small")
	}

	rc := C.mtl_recorder_prepare_mla_latents(r.handle, q.handle, compressed.handle, latent.handle, weights.handle,
		inv.handle, queries.handle, cache.handle, C.int(rows), C.int(heads), C.int(nope), C.int(rope),
		C.int(rank), C.int(pos), C.float(posDiv), boolToCInt(cache.bytes == 2), r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: MLA latent preparation failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) projectMLALatents(latent, weights, out *DeviceBuffer, rows, heads, rank, width int) error {
	buffers := [...]*DeviceBuffer{latent, weights, out}
	if err := r.checkMLABuffers(buffers[:]); err != nil {
		return err
	}
	if rows < 1 || heads < 1 || rank < 1 || width < 1 || max(rows, heads, rank, width) > math.MaxInt32 ||
		latent.n/rows/heads < rank || weights.n/heads/rank < width || out.n/rows/heads < width {
		return fmt.Errorf("metal: invalid MLA latent projection geometry or buffer size")
	}
	rc := C.mtl_recorder_project_mla_latents(r.handle, latent.handle, weights.handle, out.handle,
		C.int(rows), C.int(heads), C.int(rank), C.int(width), r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: MLA latent projection failed (%d)", int(rc))
	}
	return nil
}

func (r *Recorder) checkMLABuffers(buffers []*DeviceBuffer) error {
	if r == nil || r.handle == nil {
		return fmt.Errorf("metal: MLA requires a live recorder")
	}
	for _, b := range buffers {
		if b == nil || b.handle == nil || b.bytes != 4 {
			return fmt.Errorf("metal: MLA requires live f32 buffers")
		}
	}
	return nil
}

// RoPEPair records the fused two-band rotation (§T613): ONE dispatch rotates the q band
// (headsQ heads at element offset offQ) AND the k band (headsK heads at offK) of a fused
// QKV buffer in place, rows `stride` floats wide — replacing two RoPEAt dispatches.
func (r *Recorder) RoPEPair(qkv, inv *DeviceBuffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, posOffset int, posDiv float32) error {
	return r.recordRotaryPair(qkv, qkv, inv, seq, stride, stride, headsQ, offQ, headsK, offK, hd, half, posOffset, posDiv, 1)
}

func (r *Recorder) recordRotaryPair(q, k, inv *DeviceBuffer, seq, qStride, kStride, headsQ, offQ, headsK, offK, hd, half, posOffset int, posDiv, gain float32) error {
	if seq < 1 || qStride < headsQ*hd || kStride < headsK*hd || hd < 2 || half < 1 || 2*half > hd ||
		offQ < 0 || offK < 0 || posOffset < 0 || posDiv <= 0 || gain <= 0 ||
		q.n-offQ < (seq-1)*qStride+headsQ*hd || k.n-offK < (seq-1)*kStride+headsK*hd || inv.n < half {
		return fmt.Errorf("metal: invalid rotary pair geometry")
	}
	rc := C.mtl_recorder_rope2(r.handle, q.handle, k.handle, inv.handle,
		C.int(seq), C.int(qStride), C.int(kStride), C.int(headsQ), C.int(offQ), C.int(headsK), C.int(offK),
		C.int(hd), C.int(half), C.int(posOffset), C.float(posDiv), C.float(gain), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder rope2 failed (%d)", int(rc))
	}
	return nil
}

// RoPEPairSplit rotates the q/k bands of a fused QKV projection while scattering q, k and v into
// their contiguous attention scratch in the same dispatch. It removes the three strided Copy2D
// dispatches that otherwise erase the value of grouping mixed QKV at full-model prefill sizes.
func (r *Recorder) RoPEPairSplit(qkv, inv, q, k, v *DeviceBuffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset int, posDiv float32,
) error {
	return r.ropePairSplit(qkv, inv, q, k, v, nil, nil, seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, 0, posDiv)
}

// RoPEPairSplitF32KV rotates and splits packed query/key/value rows into
// a query buffer and float32 key/value caches. cacheOff is a float-element
// offset in both caches, independent of the rotary position.
func (r *Recorder) RoPEPairSplitF32KV(qkv, inv, q, kCache, vCache *DeviceBuffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, cacheOff int, posDiv float32,
) error {
	if hd < 2 || hd%2 != 0 || half != hd/2 || posDiv == 0 {
		return errors.New("metal: float32 cache split requires full rotary heads and a nonzero position divisor")
	}
	return r.ropePairSplit(qkv, inv, q, kCache, vCache, nil, nil, seq, stride, headsQ, offQ, headsK, offK,
		hd, half, vOff, vDim, posOffset, cacheOff, posDiv)
}

// RoPEPairSplitF16KV writes the rotated and split float32 rows and appends
// the same keys and values to half-precision caches at element offset cacheOff.
func (r *Recorder) RoPEPairSplitF16KV(qkv, inv, q, k, v, kCache, vCache *DeviceBuffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, cacheOff int, posDiv float32,
) error {
	if kCache == nil || vCache == nil || kCache.handle == nil || vCache.handle == nil || kCache.bytes != 2 || vCache.bytes != 2 {
		return errors.New("metal: RoPEPairSplitF16KV requires two live float16 caches")
	}
	if posOffset < 0 || posDiv == 0 || hd < 2 || hd%2 != 0 || half != hd/2 || headsK < 1 || headsK > math.MaxInt32/hd || vDim != headsK*hd ||
		seq < 1 || cacheOff < 0 || cacheOff > math.MaxInt32 || seq > (math.MaxInt32-cacheOff)/vDim ||
		cacheOff > kCache.n || cacheOff > vCache.n || (kCache.n-cacheOff)/seq < vDim || (vCache.n-cacheOff)/seq < vDim {
		return errors.New("metal: invalid f16 KV cache shape or offset")
	}
	return r.ropePairSplit(qkv, inv, q, k, v, kCache, vCache, seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, cacheOff, posDiv)
}

func (r *Recorder) ropePairSplit(qkv, inv, q, k, v, kCache, vCache *DeviceBuffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, posOffset, cacheOff int, posDiv float32,
) error {
	if r == nil || r.handle == nil || qkv == nil || inv == nil || q == nil || k == nil || v == nil ||
		qkv.handle == nil || inv.handle == nil || q.handle == nil || k.handle == nil || v.handle == nil ||
		qkv.bytes != 4 || inv.bytes != 4 || q.bytes != 4 || k.bytes != 4 || v.bytes != 4 {
		return errors.New("metal: RoPE split requires live float32 inputs and outputs")
	}
	if seq <= 0 || stride <= 0 || headsQ <= 0 || headsK <= 0 || hd <= 0 || half <= 0 || half > hd/2 ||
		headsQ > math.MaxInt32/hd || headsK > math.MaxInt32/hd || vDim < 1 || cacheOff < 0 || cacheOff > math.MaxInt32 || posOffset < math.MinInt32 ||
		seq > math.MaxInt32/stride || posOffset > math.MaxInt32-(seq-1) {
		return errors.New("metal: invalid RoPE split dimensions or position")
	}
	qDim, kDim := headsQ*hd, headsK*hd
	dstOff := 0
	if kCache == nil {
		dstOff = cacheOff
	}
	if stride < qDim+kDim+vDim || offQ < 0 || offQ > stride-qDim || offK < 0 || offK > stride-kDim ||
		vOff < 0 || vOff > stride-vDim || qkv.n/seq < stride || inv.n < half || q.n/seq < qDim ||
		dstOff > k.n || dstOff > v.n || (k.n-dstOff)/seq < kDim || (v.n-dstOff)/seq < vDim {
		return fmt.Errorf("metal: RoPE split shape mismatch for %d rows of stride %d, cache offset %d", seq, stride, cacheOff)
	}
	var kc, vc unsafe.Pointer
	if kCache != nil {
		kc, vc = kCache.handle, vCache.handle
	}
	rc := C.mtl_recorder_rope2_split(r.handle, qkv.handle, inv.handle, q.handle, k.handle, v.handle,
		C.int(seq), C.int(stride), C.int(headsQ), C.int(offQ), C.int(headsK), C.int(offK),
		C.int(hd), C.int(half), C.int(vOff), C.int(vDim), C.int(posOffset), C.float(posDiv), kc, vc, C.int(cacheOff), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder rope2-split failed (%d)", int(rc))
	}
	return nil
}

// SwiGLUHalves computes SiLU(gate) times up for each row of a packed
// float32 gate/up projection. Each input row contains both halves.
func (r *Recorder) SwiGLUHalves(gu, out *DeviceBuffer, rows, hidden int) error {
	if r == nil || r.handle == nil || gu == nil || gu.handle == nil || out == nil || out.handle == nil ||
		gu.bytes != 4 || out.bytes != 4 || gu.handle == out.handle || rows < 1 || hidden < 1 ||
		rows > math.MaxInt32/hidden/2 || out.n/rows < hidden || gu.n/rows/2 < hidden {
		return errors.New("metal: SwiGLUHalves requires two distinct live float32 buffers of the requested shape")
	}
	if rc := C.mtl_recorder_swiglu_halves(r.handle, gu.handle, out.handle, C.int(rows), C.int(hidden), r.takeBarrier()); rc != 0 {
		return fmt.Errorf("metal: SwiGLUHalves failed (%d)", int(rc))
	}
	return nil
}

// LayerNorm records O = layernorm(X)·gamma + beta into the command buffer over device buffers
// (GPT-2-style norm; rmsnorm is the Llama variant). x, o are rows×dim; g, b are dim-length.
func (r *Recorder) LayerNorm(x, g, b, o *DeviceBuffer, rows, dim int, eps float32) error {
	if x.n < rows*dim || o.n < rows*dim || g.n < dim || b.n < dim {
		return fmt.Errorf("metal: Recorder layernorm shape mismatch: x=%d o=%d (want %d) g=%d b=%d (want %d)", x.n, o.n, rows*dim, g.n, b.n, dim)
	}
	rc := C.mtl_recorder_layernorm(r.handle, x.handle, g.handle, b.handle, o.handle, C.int(rows), C.int(dim), C.float(eps))
	if rc != 0 {
		return fmt.Errorf("metal: Recorder layernorm failed (%d)", int(rc))
	}
	return nil
}

// QMatMulResident records O = X·dequant(W)ᵀ for uploaded or mapped Metal
// weights. X and O stay on the device and have shapes [m,K] and [m,N].
func (r *Recorder) QMatMulResident(x *DeviceBuffer, w gpudecode.Weight, o *DeviceBuffer, m int) error {
	return r.recordResidentProjection(x, w, o, m, false, !r.fullPrecisionShort || m > 32)
}

func (r *Recorder) recordResidentProjection(x *DeviceBuffer, weight gpudecode.Weight, o *DeviceBuffer, m int, accumulate, allowHalf bool) error {
	var err error
	switch w := weight.(type) {
	case *ResidentQWeight:
		if w == nil || w.handle == nil {
			return errors.New("metal: resident weight is nil or closed")
		}
		err = r.recordQuantizedProjection(x, w.handle, w.offset, w.k, w.n, w.qt, o, m, accumulate, allowHalf)
	case *mappedDecodeWeight:
		if w == nil || w.handle == nil {
			return errors.New("metal: mapped weight is nil or closed")
		}
		err = r.recordQuantizedProjection(x, w.handle, w.offset, w.k, w.n, w.qt, o, m, accumulate, allowHalf)
	case *ResidentQGroup:
		if accumulate {
			return gpudecode.ErrQuantAccUnsupported
		}
		if !allowHalf {
			return errors.New("metal: grouped quantized projection does not offer a float32 mode")
		}
		return r.QMatMulResidentGroup(x, w, o, m)
	default:
		return fmt.Errorf("metal: unsupported resident quant weight %T", weight)
	}
	runtime.KeepAlive(weight)
	return err
}

func (r *Recorder) recordQuantizedProjection(x *DeviceBuffer, weight unsafe.Pointer, offset C.size_t,
	k, n int, qt uint32, o *DeviceBuffer, m int, accumulate, allowHalf bool,
) error {
	if r == nil || r.handle == nil || x == nil || x.handle == nil || o == nil || o.handle == nil {
		return errors.New("metal: Recorder qmatmul requires a live recorder and buffers")
	}
	if accumulate {
		narrowQ5 := m == 1 && qt == qtQ5_K && k == 4096 && n == 4096
		// Avoid entering the native recorder for wider two-row shapes
		// whose residual add only has a separate dispatch.
		paired := m == 2 && (n <= int(C.MTLPairedQKMaxNarrowOutputs) ||
			qt == qtQ6_K && k == int(C.MTLPairedQKDownInputs) && n == int(C.MTLPairedQKDownOutputs))
		kQuant := (m == 1 || paired) && (qt == qtQ4_K || qt == qtQ6_K)
		if (!kQuant && !narrowQ5) || x.handle == o.handle {
			return gpudecode.ErrQuantAccUnsupported
		}
	}
	if m < 1 || x.n/m < k || o.n/m < n {
		return fmt.Errorf("metal: Recorder qmatmul shape mismatch: x=%d (want %d) o=%d (want %d)", x.n, m*k, o.n, m*n)
	}
	var rc C.int
	if accumulate {
		barrier := r.takeBarrier()
		rc = C.mtl_recorder_qmatmul_acc(r.handle, x.handle, weight, offset, o.handle,
			C.int(m), C.int(k), C.int(n), C.int(qt), barrier)
		if rc == 1 {
			r.pendingBarrier = barrier != 0
			return gpudecode.ErrQuantAccUnsupported
		}
	} else {
		cacheWeights := C.int(C.MTLProjectionCache)
		if r.batchWeightCache {
			cacheWeights = C.MTLProjectionBatchCache
		} else if r.noWeightCache {
			cacheWeights = C.MTLProjectionScratch
		} else if r.rowWeightCache {
			cacheWeights = C.MTLProjectionRowCache
		}
		rc = C.mtl_recorder_qmatmul(r.handle, x.handle, weight, offset, o.handle,
			C.int(m), C.int(k), C.int(n), C.int(qt), r.takeBarrier(), cacheWeights,
			boolToCInt(allowHalf))
	}
	if rc != 0 {
		return fmt.Errorf("metal: Recorder qmatmul failed (%d)", int(rc))
	}
	return nil
}

// SupportsPackedSwiGLU reports whether the active device can process packed gate/up weights.
func SupportsPackedSwiGLU() bool { return C.mtl_supports_packed_swiglu() != 0 }

// GatedFFNAdd adds down(SiLU(gate(x)) * up(x)) to residual. It returns false
// without encoding work if either half-precision expansion is unavailable.
func (r *Recorder) GatedFFNAdd(x *DeviceBuffer, gu, down *ResidentQWeight, residual *DeviceBuffer, rows int) (bool, error) {
	if r == nil || r.handle == nil || gu == nil || gu.handle == nil || down == nil || down.handle == nil ||
		x == nil || x.handle == nil || residual == nil || residual.handle == nil {
		return false, errors.New("metal: GatedFFNAdd requires a live recorder, weights and buffers")
	}
	if rows < 1 || gu.n%2 != 0 || gu.n/2 != down.k || gu.k != down.n ||
		rows > math.MaxInt32/max(gu.n, gu.k) || x.bytes != 4 || residual.bytes != 4 ||
		x.n/rows < gu.k || residual.n/rows < down.n {
		return false, errors.New("metal: invalid GatedFFNAdd shape or element type")
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_gated_ffn(r.handle, x.handle, gu.handle, down.handle, residual.handle,
		C.int(rows), C.int(gu.k), C.int(down.k), C.int(gu.qt), C.int(down.qt), barrier)
	runtime.KeepAlive(gu)
	runtime.KeepAlive(down)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: GatedFFNAdd failed (%d)", int(rc))
	}
	return true, nil
}

func (r *Recorder) mappedGatedFFNAdd(x *DeviceBuffer, gate, up, down *mappedDecodeWeight, residual *DeviceBuffer, rows int) (bool, error) {
	if r == nil || r.handle == nil || gate == nil || gate.handle == nil || up == nil || up.handle == nil ||
		down == nil || down.handle == nil || x == nil || x.handle == nil || residual == nil || residual.handle == nil {
		return false, errors.New("metal: mapped gated FFN requires a live recorder, weights and buffers")
	}
	if rows < 1 || gate.n > math.MaxInt32/2 || rows > math.MaxInt32/max(gate.k, 2*gate.n) ||
		gate.k != up.k || gate.n != up.n || gate.k != down.n || gate.n != down.k ||
		x.bytes != 4 || residual.bytes != 4 || x.n/rows < gate.k || residual.n/rows < down.n {
		return false, errors.New("metal: invalid mapped gated FFN shape or element type")
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_mapped_gated_ffn(r.handle, x.handle, gate.handle, gate.offset, up.handle, up.offset,
		down.handle, down.offset, residual.handle, C.int(rows), C.int(gate.k), C.int(gate.n),
		C.int(gate.qt), C.int(up.qt), C.int(down.qt), boolToCInt(r.batchWeightCache))
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	runtime.KeepAlive(down)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: mapped gated FFN failed (%d)", int(rc))
	}
	return true, nil
}

// SupportsShortPrefill reports whether the group can project batches of 2–23 rows directly.
func (g *ResidentQGroup) SupportsShortPrefill() bool {
	return g != nil && !g.closed && g.shortPrefill
}

// MaxPrefillRows bounds mapped groups to direct tiles without expanding their
// weights. A zero result means the normal recorder limits apply.
func (g *ResidentQGroup) MaxPrefillRows() int {
	if g.directOnly {
		return 32
	}
	return 0
}

// SupportsSingleToken reports whether the group can project one input row directly.
func (g *ResidentQGroup) SupportsSingleToken() bool {
	return g != nil && g.handle != nil && g.singleToken
}

// QMatMulResidentGroup projects three quantized weight segments into a common output.
// Eligible short M2 batches read the quantized segments directly. Larger
// batches use the combined f16 expansion.
func (r *Recorder) QMatMulResidentGroup(x *DeviceBuffer, g *ResidentQGroup, o *DeviceBuffer, m int) error {
	if g == nil || g.closed {
		return fmt.Errorf("metal: Recorder mixed qgroup is nil/closed")
	}
	if m < 1 || (g.directOnly && m > g.MaxPrefillRows()) || (m == 1 && !g.SupportsSingleToken()) || (m > 1 && m < 24 && !g.SupportsShortPrefill()) {
		return fmt.Errorf("metal: Recorder mixed qgroup does not support prefill size, got %d", m)
	}
	if x.n < m*g.k || o.n < m*g.n {
		return fmt.Errorf("metal: Recorder mixed qgroup shape mismatch: x=%d (want %d) o=%d (want %d)", x.n, m*g.k, o.n, m*g.n)
	}
	var segments [3]quantProjectionStorage
	for i, weight := range g.segments {
		w, _ := projectionStorage(weight)
		if w.handle == nil {
			return fmt.Errorf("metal: Recorder mixed qgroup segment %d is nil/closed", i)
		}
		segments[i] = w
	}
	ready := g.ready.Load()
	fill := C.int(0)
	if ready&qGroupExpanded == 0 {
		fill = 1
	}
	// The first short batch uses MPS even after a longer batch has populated
	// the expansion. Its setup affects the latency of subsequent batch sizes.
	want := qGroupExpanded
	direct := C.int(0)
	if m < 24 || g.directOnly {
		want = 0
		direct = 1
	} else if m <= 32 {
		want |= qGroupShortPrefill
		if ready&want == want {
			direct = 1
		}
	}
	rc := C.mtl_recorder_qmatmul_mixed3(
		r.handle, x.handle,
		segments[0].handle, segments[0].offset, C.int(segments[0].n), C.int(segments[0].qt),
		segments[1].handle, segments[1].offset, C.int(segments[1].n), C.int(segments[1].qt),
		segments[2].handle, segments[2].offset, C.int(segments[2].n), C.int(segments[2].qt),
		g.handle, o.handle, C.int(m), C.int(g.k), fill, direct, r.takeBarrier(),
	)
	runtime.KeepAlive(g)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder mixed qgroup failed (%d)", int(rc))
	}
	if ready&want != want {
		r.pendingGroups = append(r.pendingGroups, pendingQGroup{g, want})
	}
	return nil
}

// Publish only after successful GPU completion. Free discards unsubmitted work.
func (r *Recorder) publishQGroups() {
	for _, pending := range r.pendingGroups {
		pending.group.ready.Or(pending.flags)
	}
	r.pendingGroups = nil
}

// AddBias records O[i,j] = X[i,j] + B[j] into the command buffer over device buffers (x, o are
// rows×n; b is the n-length bias) — the broadcast bias-add multi-token GPT steps need (§T423).
func (r *Recorder) AddBias(x, b, o *DeviceBuffer, rows, n int) error {
	if x.n < rows*n || o.n < rows*n || b.n < n {
		return fmt.Errorf("metal: Recorder addbias shape mismatch: x=%d o=%d (want ≥%d) b=%d (want ≥%d)", x.n, o.n, rows*n, b.n, n)
	}
	rc := C.mtl_recorder_addbias(r.handle, x.handle, b.handle, o.handle, C.int(rows), C.int(n), r.takeBarrier())
	if rc != 0 {
		return fmt.Errorf("metal: Recorder addbias failed (%d)", int(rc))
	}
	return nil
}

// HostSync records a point where the GPU pauses. When the command buffer
// runs, fn executes on the calling goroutine of Finish or Wait after all
// earlier work has completed, and later work starts after fn returns. fn may
// read and write shared buffers. An error from fn is returned by Finish or
// Wait; the GPU still continues, so its results are then undefined.
func (r *Recorder) HostSync(fn func() error) error {
	if r.handle == nil || fn == nil {
		return errors.New("metal: Recorder host sync needs an open recorder and a function")
	}
	if r.hostEvent == nil {
		r.hostEvent = C.mtl_shared_event_new()
		if r.hostEvent == nil {
			return errors.New("metal: cannot create a shared event")
		}
	}
	r.hostValue += 2
	if rc := C.mtl_recorder_host_sync(r.handle, r.hostEvent, C.uint64_t(r.hostValue-1), C.uint64_t(r.hostValue)); rc != 0 {
		r.hostValue -= 2
		return fmt.Errorf("metal: Recorder host sync failed (%d)", int(rc))
	}
	r.pendingBarrier = false
	r.hostTasks = append(r.hostTasks, fn)
	return nil
}

// runHostTasks serves the HostSync points of a committed command buffer in order.
func (r *Recorder) runHostTasks() error {
	if len(r.hostTasks) == 0 {
		return nil
	}
	tasks := r.hostTasks
	r.hostTasks = r.hostTasks[:0]
	first := r.hostValue - 2*uint64(len(tasks))
	var err error
	for i, fn := range tasks {
		value := first + 2*uint64(i) + 1
		if rc := C.mtl_recorder_await_event(r.handle, r.hostEvent, C.uint64_t(value)); rc != 0 {
			// Release every remaining wait so the command buffer can end.
			C.mtl_shared_event_signal(r.hostEvent, C.uint64_t(r.hostValue))
			return errors.Join(err, fmt.Errorf("metal: command buffer ended before host sync %d (%d)", i, int(rc)))
		}
		if err == nil {
			err = fn()
		}
		C.mtl_shared_event_signal(r.hostEvent, C.uint64_t(value+1))
	}
	return err
}

// Finish submits the command buffer and waits.
func (r *Recorder) Finish() error {
	if len(r.hostTasks) > 0 {
		if err := r.Commit(); err != nil {
			return err
		}
		return r.Wait()
	}
	rc := C.mtl_recorder_finish(r.handle)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder finish failed (%d)", int(rc))
	}
	r.publishQGroups()
	return nil
}

// Commit submits the command buffer WITHOUT waiting — the encode-overlap split (§T614):
// the host encodes the next step's command buffer while this one executes on the GPU.
// Pair with Wait; a committed recorder must not record further ops.
func (r *Recorder) Commit() error {
	rc := C.mtl_recorder_commit(r.handle)
	if rc != 0 {
		return fmt.Errorf("metal: Recorder commit failed (%d)", int(rc))
	}
	return nil
}

// Wait blocks until a Commit'ed command buffer completes on the GPU.
func (r *Recorder) Wait() error {
	hostErr := r.runHostTasks()
	rc := C.mtl_recorder_wait(r.handle)
	if hostErr != nil {
		return hostErr
	}
	if rc != 0 {
		return fmt.Errorf("metal: Recorder wait failed (%d)", int(rc))
	}
	r.publishQGroups()
	return nil
}

// LastGPUSeconds returns the GPU-side duration of the most recently waited command buffer,
// from the device timestamps — free of host submit/wake jitter.
func LastGPUSeconds() float64 { return float64(C.mtl_last_gpu_seconds()) }

// SetQ4KDequantGemmF16 toggles the f16 short-prompt weight path (Q4_K only), which expands the
// weight to half instead of float and runs an f16 GEMM. On by default. It halves the weight bytes,
// which helps only while the GEMM is bandwidth-bound, so it is additionally gated on M.
func SetQ4KDequantGemmF16(on bool) {
	var v C.int
	if on {
		v = 1
	}
	C.mtl_set_q4k_dq_gemm_f16(v)
}

// SetQ4KDequantGemmF16MaxM sets the largest M that takes the f16 path. Above it the GEMM is
// compute-bound and f16 measures ~3% slower, so widening this is a pessimization, not a tuning knob.
//
// NOTE: this only takes effect when the weight cache is DISABLED. With the cache on (the default)
// the cap is 512, chosen end-to-end — see the measured sweep in metal_bridge.m. A probe that varies
// this setter while the cache is enabled measures nothing and will look like insensitivity.
func SetQ4KDequantGemmF16MaxM(m int) { C.mtl_set_q4k_dq_gemm_f16_max_m(C.int(m)) }

// SetF16MinN sets the smallest output width N that takes the f16 expand-then-GEMM path. Narrow
// projections otherwise fall to the cooperative quantized kernel, which re-reads the weight per
// row-group and so costs per row at prefill batch sizes.
func SetF16MinN(n int) { C.mtl_set_f16_min_n(C.int(n)) }

// SetSplitKDecode toggles split-K (flash-decoding) attention for sq==1, dk==64. The single-pass
// kernel launches only `heads` threadgroups of 32 threads, running decode attention at a few percent
// occupancy; splitting the key range multiplies parallelism by the chunk count. On by default.
func SetSplitKDecode(on bool) {
	var v C.int
	if on {
		v = 1
	}
	C.mtl_set_splitk_decode(v)
}

// SetSplitKChunks caps how many key-chunks split-K attention divides the context into. More chunks
// means more threadgroups (the mechanism that makes split-K win) but more per-chunk partials to
// merge in the second pass.
func SetSplitKChunks(n int) { C.mtl_set_splitk_chunks(C.int(n)) }

// SetSplitKPerChunk sets how many keys each split-K chunk covers. Fewer keys per chunk means more
// threadgroups — the mechanism that makes split-K win — at the cost of more partials to merge.
func SetSplitKPerChunk(n int) { C.mtl_set_splitk_perchunk(C.int(n)) }

// SetSplitKHalfDK selects the split-K pass-1 variant whose lane pairs each own half of dk, halving
// per-thread register arrays at the cost of twice the loop iterations and one extra shuffle per key.
func SetSplitKHalfDK(on bool) {
	var v C.int
	if on {
		v = 1
	}
	C.mtl_set_splitk_half(v)
}

// SetSplitKQuadDK selects the split-K pass-1 variant whose lane QUADS each own a quarter of dk.
func SetSplitKQuadDK(on bool) {
	var v C.int
	if on {
		v = 1
	}
	C.mtl_set_splitk_quad(v)
}

// SetSplitKFused controls the default one-dispatch f16-KV dk-64 decode path that keeps split-K
// partials in threadgroup memory. False selects two-pass execution for diagnostics; F32 and
// unsupported shapes always retain their established paths.
func SetSplitKFused(on bool) {
	var v C.int
	if on {
		v = 1
	}
	C.mtl_set_splitk_fused(v)
}

// ProbeSplitKHalfOccupancy reports maxTotalThreadsPerThreadgroup for the half-dk pass-1 variant.
func ProbeSplitKHalfOccupancy() int {
	var out [8]C.int
	if C.mtl_probe_pipeline_occupancy(&out[0]) != 0 {
		return -1
	}
	return int(out[5])
}

// SetWeightCacheGB sets the persistent expanded-weight cache budget in gigabytes, or disables it
// with 0. It now DEFAULTS to an eighth of physical RAM capped at 4 GB rather than to off.
//
// Expanding a quantized weight for a dense GEMM is the ENTIRE fixed cost of a prefill pass — 37.03
// ms/pass for TinyLlama-1.1B Q4_K_M, against 0.00 ms for the cooperative path that does not expand —
// and it is redone every pass over weights that never change. Caching removes it, which matters most
// for short prompts where it is over half the pass.
//
// The cost is memory: the expansion is held in f16, roughly 3x the size of the quantized file (~1.94
// GB for TinyLlama's 636 MB). Weights past the budget silently fall back to per-pass expansion, so a
// too-small budget is slow rather than wrong. Enabling it also lifts the f16 path's M cap, since
// without a per-pass expansion the f16 GEMM's ~3% at large M is worth taking.
func SetWeightCacheGB(gb float64) { swapWeightCacheGB(gb) }

func swapWeightCacheGB(gb float64) float64 { return float64(C.mtl_set_weight_cache(C.double(gb))) }

// WeightCacheStats reports hits and misses since the last SetWeightCacheGB, and
// the bytes currently reserved by active resident weights and projection groups.
// Closing a weight releases its cache reservation.
// A miss count equal to the number of distinct weights and hits thereafter is the expected pattern;
// misses that keep climbing mean the budget is too small.
func WeightCacheStats() (hits, misses int, bytes float64) {
	var h, m C.int
	var b C.double
	C.mtl_weight_cache_stats(&h, &m, &b, nil)
	return int(h), int(m), float64(b)
}

// DecodeWeightCacheMemory reports the current expansion bytes and shared cache limit.
func (Backend) DecodeWeightCacheMemory() (used, limit int64) {
	var bytes, capacity C.double
	C.mtl_weight_cache_stats(nil, nil, &bytes, &capacity)
	return int64(bytes), int64(capacity)
}

// ProbeReadBandwidth times a pure streaming read over the given number of bytes using the same
// threadgroup shape as the cooperative quantized matmul, and returns the best GPU seconds. Compared
// against the real kernel it separates a memory ceiling from a dequant-ALU limit.
func ProbeReadBandwidth(bytes float64, reps int) float64 {
	return float64(C.mtl_probe_read_bw(C.double(bytes), C.int(reps)))
}

// ProbeEncoderCost times n trivial dispatches packed per-to-an-encoder, isolating per-dispatch from
// per-encoder overhead. A decode step issues a few hundred dispatches, so the gap between per=1 and
// per=n says how much of a token is spent switching encoders rather than computing.
func ProbeEncoderCost(n, per, reps int) float64 {
	return float64(C.mtl_probe_encoder_cost(C.int(n), C.int(per), C.int(reps)))
}

// ProbeDecodeAttnOccupancy reports maxTotalThreadsPerThreadgroup for the generic, dk=64 and dk=128
// decode attention pipelines. The value is dictated by register pressure, so it distinguishes "this
// kernel is latency-bound because it cannot fit enough simdgroups per core" from other causes.
func ProbeDecodeAttnOccupancy() (generic, dk64, dk128 int) {
	var out [8]C.int
	if C.mtl_probe_pipeline_occupancy(&out[0]) != 0 {
		return -1, -1, -1
	}
	return int(out[0]), int(out[1]), int(out[2])
}

// ProbeSplitKOccupancy reports maxTotalThreadsPerThreadgroup for the two split-K attention passes.
func ProbeSplitKOccupancy() (p1, p2 int) {
	var out [8]C.int
	if C.mtl_probe_pipeline_occupancy(&out[0]) != 0 {
		return -1, -1
	}
	return int(out[3]), int(out[4])
}

// CheckSGGemm runs the hand-written GEMM on real data so its result can be verified.
func CheckSGGemm(a, b []float32, m, k, n int) ([]float32, error) {
	c := make([]float32, m*n)
	rc := C.mtl_check_sg_gemm((*C.float)(&a[0]), (*C.float)(&b[0]), (*C.float)(&c[0]),
		C.int(m), C.int(k), C.int(n))
	if rc != 0 {
		return nil, fmt.Errorf("metal: sg_gemm check failed (%d)", int(rc))
	}
	return c, nil
}

// ProbeSGGemm times the hand-written tiled simdgroup GEMM. It exists to price replacing MPS, not
// to be used in the model path.
func ProbeSGGemm(m, k, n, reps int) float64 {
	return float64(C.mtl_probe_sg_gemm(C.int(m), C.int(k), C.int(n), C.int(reps)))
}

// ProbeGEMMDtypeCold times an MPS GEMM over nbuf rotating weight buffers, so no weight stays
// cache-resident — the regime a real forward pass runs in. Use it, not ProbeGEMMDtype, whenever the
// comparison depends on how many bytes a format reads.
func ProbeGEMMDtypeCold(m, k, n int, f16 bool, nbuf int) float64 {
	var h C.int
	if f16 {
		h = 1
	}
	return float64(C.mtl_probe_gemm_cold(C.int(m), C.int(k), C.int(n), h, C.int(nbuf)))
}

// ProbeGEMMDtype times an MPS GEMM [m,k]·[k,n] in f16 or f32 and returns the best per-GEMM GPU
// seconds. It allocates its own buffers, so it answers "is an f16 GEMM faster at this shape" without
// any of the f16 dequantize/convert plumbing existing yet. Returns a negative value on failure.
func ProbeGEMMDtype(m, k, n int, f16 bool, reps int) float64 {
	var h C.int
	if f16 {
		h = 1
	}
	return float64(C.mtl_probe_gemm_dtype(C.int(m), C.int(k), C.int(n), h, C.int(reps)))
}

// SetQ4KMatrixUnit toggles the matrix-unit Q4_K path (M>=8). Test seam: it lets a parity test
// obtain the cooperative kernel's result for the same inputs.
func SetQ4KMatrixUnit(on bool) {
	v := C.int(0)
	if on {
		v = 1
	}
	C.mtl_set_q4k_mm(v)
}

// DequantQ4K records the dequantization of a resident Q4_K weight into a dense f32 [K][N] buffer,
// the operand order MPS GEMM consumes.
func (r *Recorder) DequantQ4K(w *ResidentQWeight, o *DeviceBuffer) error {
	if w == nil || w.handle == nil {
		return fmt.Errorf("metal: DequantQ4K: resident weight is nil/closed")
	}
	if o.n < w.k*w.n {
		return fmt.Errorf("metal: DequantQ4K: output %d < %d", o.n, w.k*w.n)
	}
	rc := C.mtl_recorder_dequant_qk(r.handle, w.handle, 0, o.handle, C.int(w.k), C.int(w.n), C.int(w.qt))
	if rc != 0 {
		return fmt.Errorf("metal: DequantQ4K failed (%d)", int(rc))
	}
	return nil
}

// SetQ4KDequantGemm toggles the prompt-processing path (expand the Q4_K weight once, then a dense
// GEMM) used above the measured batch-size crossover.
func SetQ4KDequantGemm(on bool) {
	v := C.int(0)
	if on {
		v = 1
	}
	C.mtl_set_q4k_dq_gemm(v)
}

// FlashMM records matrix-unit attention with 64 features per head. For a cached
// causal prompt, query row i attends through key sk-sq+i. On M2, explicit
// FlashMM can split a long key range into independently accumulated softmax
// partitions. Its float32 reduction order can differ from [Recorder.MHA].
func (r *Recorder) FlashMM(q, k, v, o *DeviceBuffer, sq, sk, dm, heads, kvHeads, causal int, scale float32) error {
	if r == nil || r.handle == nil || q == nil || k == nil || v == nil || o == nil {
		return errors.New("metal: FlashMM requires a live recorder and four device buffers")
	}
	if sq < 1 || sk < 1 || dm <= 0 || dm%64 != 0 || heads != dm/64 || kvHeads < 1 || heads%kvHeads != 0 ||
		q.bytes != 4 || k.bytes != 4 || v.bytes != 4 || o.bytes != 4 ||
		q.n/sq < dm || o.n/sq < dm || k.n/sk < kvHeads*64 || v.n/sk < kvHeads*64 {
		return fmt.Errorf("metal: FlashMM shape mismatch for %d queries, %d keys, width %d, heads %d/%d", sq, sk, dm, heads, kvHeads)
	}
	rc := C.mtl_recorder_flash_mm(r.handle, q.handle, k.handle, v.handle, o.handle,
		C.int(sq), C.int(sk), C.int(dm), C.int(heads), C.int(kvHeads), C.int(causal), C.float(scale))
	if rc != 0 {
		return fmt.Errorf("metal: FlashMM failed (%d)", int(rc))
	}
	return nil
}

// SetFlashMM enables or disables matrix-unit attention on supported devices.
// Tiled prefill can use a different float32 reduction order. Disabling this
// selects the ordinary attention path.
func SetFlashMM(on bool) {
	v := C.int(0)
	if on {
		v = 1
	}
	C.mtl_set_flash_mm(v)
}

// ProbeMixedMMA reports whether this device compiles half-input MMA into a float accumulator.
func ProbeMixedMMA() int { return int(C.mtl_probe_mixed_mma()) }

func (r *Recorder) Free() {
	if r.handle != nil {
		if len(r.hostTasks) > 0 {
			// Unblock an abandoned command buffer before releasing it.
			C.mtl_shared_event_signal(r.hostEvent, C.uint64_t(r.hostValue))
		}
		C.mtl_recorder_free(r.handle)
		r.handle = nil
	}
	r.pendingGroups = nil
	r.hostTasks = r.hostTasks[:0]
	if r.hostEvent != nil {
		C.mtl_shared_event_free(r.hostEvent)
		r.hostEvent, r.hostValue = nil, 0
	}
}

// chainMatMulReLU records an MPS matmul then a ReLU into one command buffer over a
// device-resident intermediate (§T369) — the record-mode chaining proof for ADR-0019
// Phase 2. Returns Out = relu(A·B).
func chainMatMulReLU(a, b []float32, m, k, n int) ([]float32, error) {
	out := make([]float32, m*n)
	rc := C.mtl_chain_matmul_relu(
		(*C.float)(&a[0]), (*C.float)(&b[0]), (*C.float)(&out[0]),
		C.int(m), C.int(k), C.int(n))
	if rc != 0 {
		return nil, fmt.Errorf("metal: chain matmul-relu failed (%d)", int(rc))
	}
	return out, nil
}

//go:embed kernels/q4k_matmul.metal
var q4kMMSource string

//go:embed kernels/m2_prefill.metal
var m2PrefillSource string

//go:embed kernels/low_k_decode.metal
var lowKDecodeSource string

//go:embed kernels/iq_grid.metal
var iqGridSource string

//go:embed kernels/dense_projection.metal
var denseProjectionSource string

//go:embed kernels/quant_expand.metal
var quantExpandSource string

func init() {
	concurrentDecodeRecorder.Store(true)
	if Available() {
		C.mtl_set_q4k_mm_source((*C.char)(unsafe.Pointer(unsafe.StringData(q4kMMSource))), C.size_t(len(q4kMMSource)))
		C.mtl_set_m2_prefill_source((*C.char)(unsafe.Pointer(unsafe.StringData(m2PrefillSource))), C.size_t(len(m2PrefillSource)))
		C.mtl_set_low_k_decode_source((*C.char)(unsafe.Pointer(unsafe.StringData(lowKDecodeSource))), C.size_t(len(lowKDecodeSource)))
		C.mtl_set_iq_grid_source((*C.char)(unsafe.Pointer(unsafe.StringData(iqGridSource))), C.size_t(len(iqGridSource)))
		C.mtl_set_dense_projection_source((*C.char)(unsafe.Pointer(unsafe.StringData(denseProjectionSource))), C.size_t(len(denseProjectionSource)))
		C.mtl_set_quant_expand_source((*C.char)(unsafe.Pointer(unsafe.StringData(quantExpandSource))), C.size_t(len(quantExpandSource)))
		backend.Register(Backend{})
	}
	// no device → not registered → feature detection via backend.Available() (§I4/§V4)
}

// RMSNormMatVec normalizes and projects one row against a narrow [k,n] float32 matrix.
func (r *Recorder) RMSNormMatVec(x, gain, weights, normalized, out *DeviceBuffer, k, n int, eps float32) (bool, error) {
	if k < 2048 || k > 4096 || k%256 != 0 || n != 64 {
		return false, nil
	}
	if r == nil || r.handle == nil {
		return false, errors.New("metal: RMSNorm matvec requires a live recorder")
	}
	buffers := [...]struct {
		b *DeviceBuffer
		n int
	}{{x, k}, {gain, k}, {weights, k * n}, {normalized, k}, {out, n}}
	for _, b := range buffers {
		if b.b == nil || b.b.handle == nil || b.b.bytes != 4 || b.b.n < b.n {
			return false, errors.New("metal: RMSNorm matvec requires live float32 buffers")
		}
	}
	for i, b := range buffers[3:] {
		for _, other := range buffers[:3+i] {
			if b.b.handle == other.b.handle {
				return false, errors.New("metal: RMSNorm matvec input and output buffers overlap")
			}
		}
	}
	barrier := r.takeBarrier()
	rc := C.mtl_recorder_rmsnorm_f32_matvec(r.handle, x.handle, gain.handle, weights.handle,
		normalized.handle, out.handle, C.int(k), C.int(n), C.float(eps), barrier)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: RMSNorm matvec failed (%d)", int(rc))
	}
	return true, nil
}
