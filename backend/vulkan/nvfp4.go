//go:build vulkan && cgo

package vulkan

// #include "vk_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/tensor"
)

//go:embed shaders/qmatmul_nvfp4.spv
var qmatmulNVFP4Spirv []byte

//go:embed shaders/qmatmul_nvfp4_coop.spv
var qmatmulNVFP4CoopSpirv []byte

func qMatMulNVFP4(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Dtype() != tensor.F32 || x.Shape()[1] != k {
		return nil, fmt.Errorf("vulkan: NVFP4 projection requires float32 [M,%d], got %s %v", k, x.Dtype(), x.Shape())
	}
	m := x.Shape()[0]
	if k <= 0 || k%64 != 0 || k > math.MaxInt32 || n < 0 || n > math.MaxInt32 || len(weight) > math.MaxInt32 ||
		len(weight) != n*(k/64*36) || m > math.MaxInt32/max(1, n) {
		return nil, fmt.Errorf("vulkan: invalid NVFP4 dimensions %dx%dx%d for %d weight bytes", m, k, n, len(weight))
	}
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 || n == 0 {
		return out, nil
	}
	xc := x.Contiguous()
	xp, wp, op := (*C.float)(&xc.Storage().F32()[xc.Offset()]), (*C.uchar)(unsafe.Pointer(&weight[0])), (*C.float)(&out.Storage().F32()[0])
	var rc C.int
	if m == 1 && n <= 65535 {
		spv := qmatmulNVFP4CoopSpirv
		rc = C.vk_qmatmul_coop((*C.uint32_t)(unsafe.Pointer(&spv[0])), C.int(len(spv)), xp, wp, op, C.int(m), C.int(k), C.int(n), C.int(len(weight)))
	} else {
		spv := qmatmulNVFP4Spirv
		rc = C.vk_qmatmul_bytes((*C.uint32_t)(unsafe.Pointer(&spv[0])), C.int(len(spv)), xp, wp, op, C.int(m), C.int(k), C.int(n), C.int(len(weight)))
	}
	if rc != 0 {
		return nil, fmt.Errorf("vulkan: NVFP4 projection failed (%d)", int(rc))
	}
	return out, nil
}
