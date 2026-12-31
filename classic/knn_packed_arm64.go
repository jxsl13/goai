//go:build darwin && arm64 && !purego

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

//go:noescape
func knnDotScores(dst *int32, codes, q *uint32, norms *int32, groups, tiles int, minima *[knnTile]int32)

//go:noescape
func knnMaskScores(dst *uint64, scores *int32, tiles int, limit int32)

func knnBlockScores(scores []int32, codes, q []knnWord, norms []int32, mins *[knnTile]int32) {
	knnDotScores(&scores[0], &codes[0], &q[0], &norms[0], len(q), len(scores)/knnTile, mins)
}

func knnBlockMasks(masks []uint64, scores []int32, limit int32) {
	knnMaskScores(&masks[0], &scores[0], len(masks), limit)
}

//go:noescape
func knnPack16(dst *uint32, row, center *float64, blocks int, scale, bias float64) (norm int32, residual float64)

func packKNNPrefix(dst []knnWord, row, center []float64, scale float64) (int, int32, float64) {
	blocks := len(row) / 16
	if blocks == 0 {
		return 0, 0, 0
	}
	norm, residual := knnPack16(&dst[0], &row[0], &center[0], blocks, scale, 0x1.8p52+knnZero)
	return blocks * 16, norm, residual
}

//go:noescape
func knnExtrema(lo, hi, row *float64, blocks int)

func knnRangePrefix(lo, hi, row []float64) int {
	blocks := len(row) / 8
	if blocks > 0 {
		knnExtrema(&lo[0], &hi[0], &row[0], blocks)
	}
	return blocks * 8
}

//go:noescape
func knnProjection(row, center, direction *float64, blocks int) float64

func knnProjectionPrefix(row, center, direction []float64) (int, float64) {
	blocks := len(row) / 8
	if blocks < 2 {
		return 0, 0
	}
	return blocks * 8, knnProjection(&row[0], &center[0], &direction[0], blocks)
}

//go:noescape
func knnQuery16(dst *uint32, row, center *float64, blocks int, scale, bias float64) (norm int32, residual float64)

func packQueryPrefix(dst []knnWord, row, center []float64, scale float64) (int, int32, float64) {
	blocks := len(row) / 16
	if blocks < 2 {
		return 0, 0, 0
	}
	norm, errSq := knnQuery16(&dst[0], &row[0], &center[0], blocks, scale, 0x1.8p52+knnZero)
	return blocks * 16, norm, errSq
}
