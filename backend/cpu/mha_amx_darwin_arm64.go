//go:build !goexperiment.simd

package cpu

import (
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/simd"
)

func init() {
	if bf16amx.Available() {
		mhaForwardF32AMX = mhaForwardF32AMXCompute
		mhaForwardF64AMX = mhaForwardF64AMXCompute
		mhaBackwardF64AMX = mhaBackwardF64AMXCompute
		halfMHAHead = halfMHAHeadAMX
		halfMHAForward = func(q, k, v, out []float64, g mhaGeo) bool {
			return mhaForwardAMX(q, k, v, out, g, 128, 1, mhaBoundedF64Inputs, simd.ExpSumF64Exact)
		}
	}
}

func mhaForwardF32AMXCompute(q, k, v, out []float32, geo mhaGeo) bool {
	// Match the exact NEON score kernel's four independent dot-product lanes.
	return mhaForwardAMX(q, k, v, out, geo, mhaAMXF32MinSeq, 4, mhaFiniteInputs, simd.ExpSumF64)
}

func mhaForwardF64AMXCompute(q, k, v, out []float64, geo mhaGeo) bool {
	minimum := 256
	if geo.rep > 1 && geo.sq == geo.sk {
		minimum = 128
	}
	return mhaForwardAMX(q, k, v, out, geo, minimum, 1, mhaBoundedF64Inputs, simd.ExpSumF64Exact)
}

func mhaForwardAMX[T float32 | float64](q, k, v, out []T, geo mhaGeo, minSeq, lanes int,
	bounded func(...[]T) bool, expSum func([]float64, []float64, float64) float64,
) bool {
	const rowTile, colTile = 16, 32
	sq, sk, dk := geo.sq, geo.sk, geo.dk
	if sq < minSeq || sk < minSeq || sq%rowTile != 0 || sk%colTile != 0 || dk < colTile || dk%colTile != 0 ||
		geo.slopes != nil || geo.window != 0 || !(geo.scale > 0 && geo.scale <= 1) ||
		!bounded(q[:sq*geo.dm], k[:sk*geo.kvDM], v[:sk*geo.kvDM]) {
		return false
	}
	laneDim := dk / lanes
	keyTiles, queryTiles, valueTiles := sk/colTile, sq/rowTile, dk/colTile
	kvHeads := geo.heads / geo.rep
	kvElements := sk * geo.kvDM
	pack := borrowF64AMXScratch(2 * kvElements)
	defer releaseF64AMXScratch(pack)
	packed := alignF64GemmPanel(*pack, 2*kvElements)
	packedKeys, packedValues := packed[:kvElements], packed[kvElements:]
	tiles := keyTiles + valueTiles
	parallelWork(tiles*kvHeads, colTile*max(dk, sk), func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			kv, panel := tile/tiles, tile%tiles
			if panel < keyTiles {
				col := panel * colTile
				dst := packedKeys[(kv*sk+col)*dk:][:colTile*dk]
				packAMXAttentionPanel(dst, k[kv*dk:], col, colTile, dk, geo.kvDM, false)
			} else {
				col := (panel - keyTiles) * colTile
				dst := packedValues[(kv*dk+col)*sk:][:colTile*sk]
				packAMXAttentionPanel(dst, v[kv*dk:], col, colTile, sk, geo.kvDM, true)
			}
		}
	})
	out64, _ := any(out).([]float64)
	out32, _ := any(out).([]float32)
	parallelWork(geo.heads*queryTiles, rowTile*sk*dk, func(lo, hi int) {
		queryCells, scoreCells := rowTile*dk, rowTile*sk
		size := queryCells + (lanes+1)*scoreCells
		if out64 == nil {
			size += queryCells
		}
		work := getF64GemmPack(size + 32)
		defer putF64GemmPack(work)
		scratch := alignF64GemmPanel(*work, size)
		packedQueries := scratch[:queryCells]
		scores := scratch[queryCells:][:lanes*scoreCells]
		packedWeights := scratch[queryCells+lanes*scoreCells:][:scoreCells]
		for tile := lo; tile < hi; tile++ {
			h, first := tile/queryTiles, (tile%queryTiles)*rowTile
			kv := h / geo.rep
			packAMXAttentionPanel(packedQueries, q[h*dk:], first, rowTile, dk, geo.dm, false)
			_, common := geo.bounds(first)
			_, maxKey := geo.bounds(first + rowTile - 1)
			for lane := 0; lane < lanes; lane++ {
				for j := 0; j < maxKey; j += colTile {
					key := (kv*sk+j)*dk + lane*laneDim*colTile
					bf16amx.TileF64(&packedQueries[lane*laneDim*rowTile], &packedKeys[key],
						&scores[lane*scoreCells+j], laneDim, sk)
				}
			}
			for r := range rowTile {
				_, jmax := geo.bounds(first + r)
				weights := scores[r*sk:][:jmax]
				var peak float64
				if lanes == 4 {
					s1 := scores[scoreCells+r*sk:][:jmax]
					s2 := scores[2*scoreCells+r*sk:][:jmax]
					s3 := scores[3*scoreCells+r*sk:][:jmax]
					peak = scaleAMXAttentionScores(weights, s1, s2, s3, geo.scale)
				} else {
					peak = scaleAttentionScores(weights, geo.scale)
				}
				divideAttentionRow(weights, expSum(weights, weights, peak))
				if saved := geo.savedF64.row(h, first+r); saved != nil {
					copy(saved, weights)
				}
			}
			// Every query sees the common key prefix. Append each query's
			// remaining causal keys in order after the matrix product.
			packF64AMXPanel(packedWeights, scores, 0, rowTile, common, sk, false)
			dst, stride := scratch[queryCells+(lanes+1)*scoreCells:], dk
			if out64 != nil {
				dst, stride = out64[first*geo.dm+h*dk:], geo.dm
			}
			for d := 0; d < dk; d += colTile {
				values := packedValues[(kv*dk+d)*sk:]
				bf16amx.TileF64(&packedWeights[0], &values[0], &dst[d], common, stride)
				for r := range rowTile {
					_, jmax := geo.bounds(first + r)
					if jmax > common {
						mhaWeightedValuesF64NEON(&dst[r*stride+d], &values[common*colTile],
							&scores[r*sk+common], colTile, colTile, jmax-common, true)
					}
				}
			}
			if out32 != nil {
				unpackF32AMXAttention(&out32[first*geo.dm+h*dk], &dst[0], rowTile, dk, geo.dm)
			}
		}
	})
	return true
}

// Pack float32 operands directly into AMX panels. Queries and keys
// separate the dot-product lanes, whereas value panels are key-major.
func packAMXAttentionPanel[T float32 | float64](dst []float64, src []T, start, width, features, stride int, featureMajor bool) {
	if src64, ok := any(src).([]float64); ok {
		packF64AMXPanel(dst, src64, start, width, features, stride, featureMajor)
		return
	}
	src32 := any(src).([]float32)
	if featureMajor {
		packF32AMXAttentionValues(&dst[0], &src32[start], features, stride)
		return
	}
	packF32AMXAttentionLanes(&dst[0], &src32[start*stride], width, features, stride)
}

//go:noescape
func packF32AMXAttentionLanes(dst *float64, src *float32, width, features, stride int)

// Pack the 32 columns of a value panel from each source row.
//
//go:noescape
func packF32AMXAttentionValues(dst *float64, src *float32, rows, stride int)

//go:noescape
func unpackF32AMXAttention(dst *float32, src *float64, rows, width, stride int)

//go:noescape
func scaleAMXAttentionScoresNEON(score0, score1, score2, score3 *float64, count int, scale float64) (peak float64)

// Keep the dot4 reduction order and the sign of the first maximum zero.
func scaleAMXAttentionScores(dst, a, b, c []float64, scale float64) float64 {
	count := len(dst) &^ 7
	peak := math.Inf(-1)
	if count > 0 {
		peak = scaleAMXAttentionScoresNEON(&dst[0], &a[0], &b[0], &c[0], count, scale)
	}
	for j := count; j < len(dst); j++ {
		value := ((dst[j] + a[j]) + (b[j] + c[j])) * scale
		dst[j] = value
		if value > peak {
			peak = value
		}
	}
	if peak == 0 {
		for _, value := range dst {
			if value == 0 {
				return value
			}
		}
	}
	return peak
}
