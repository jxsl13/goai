//go:build darwin && arm64 && goexperiment.simd

package classic

import (
	"syscall"
)

var knnPackedAvailable = func() bool {
	flag, err := syscall.SysctlUint32("hw.optional.arm.FEAT_DotProd")
	return err == nil && flag != 0
}()

type knnWord = uint32

const knnZero = 128
const knnLaneBits = 8
const knnReverseQuery = false

//go:noescape
func knnDotMasks(dst *uint64, codes, q *uint32, norms *int32, groups, tiles int, limit int32)

func knnScoreMasks(dst []uint64, codes, q []knnWord, norms []int32, limit int32) {
	knnDotMasks(&dst[0], &codes[0], &q[0], &norms[0], len(q), len(dst), limit)
}
