//go:build !goexperiment.simd

package cpu

import (
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/simd"
)

func init() {
	if bf16amx.Available() {
		mhaForwardF64AMX = mhaForwardF64AMXCompute
		mhaBackwardF64AMX = mhaBackwardF64AMXCompute
	}
}

func mhaForwardF64AMXCompute(q, k, v, out []float64, geo mhaGeo) bool {
	const rowTile, colTile = 16, 32
	sq, sk, dk := geo.sq, geo.sk, geo.dk
	if sq < 256 || sk < 256 || sq%rowTile != 0 || sk%colTile != 0 || dk < colTile || dk%colTile != 0 ||
		geo.slopes != nil || geo.window != 0 || !(geo.scale > 0 && geo.scale <= 1) ||
		!mhaBoundedF64Inputs(q[:sq*geo.dm], k[:sk*geo.kvDM], v[:sk*geo.kvDM]) {
		return false
	}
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
				packF64AMXPanel(dst, k[kv*dk:], col, colTile, dk, geo.kvDM, false)
			} else {
				col := (panel - keyTiles) * colTile
				dst := packedValues[(kv*dk+col)*sk:][:colTile*sk]
				packF64AMXPanel(dst, v[kv*dk:], col, colTile, sk, geo.kvDM, true)
			}
		}
	})
	parallelWork(geo.heads*queryTiles, rowTile*sk*dk, func(lo, hi int) {
		queryCells, scoreCells := rowTile*dk, rowTile*sk
		size := queryCells + 2*scoreCells
		work := getF64GemmPack(size + 32)
		defer putF64GemmPack(work)
		scratch := alignF64GemmPanel(*work, size)
		packedQueries := scratch[:queryCells]
		scores := scratch[queryCells : queryCells+scoreCells]
		packedWeights := scratch[queryCells+scoreCells:]
		for tile := lo; tile < hi; tile++ {
			h, first := tile/queryTiles, (tile%queryTiles)*rowTile
			kv := h / geo.rep
			packF64AMXPanel(packedQueries, q[h*dk:], first, rowTile, dk, geo.dm, false)
			_, common := geo.bounds(first)
			_, maxKey := geo.bounds(first + rowTile - 1)
			for j := 0; j < maxKey; j += colTile {
				packed := packedKeys[(kv*sk+j)*dk:]
				bf16amx.TileF64(&packedQueries[0], &packed[0], &scores[j], dk, sk)
			}
			for r := range rowTile {
				i := first + r
				_, jmax := geo.bounds(i)
				weights := scores[r*sk : r*sk+jmax]
				peak := math.Inf(-1)
				for j, score := range weights {
					weight := score * geo.scale
					weights[j] = weight
					if weight > peak {
						peak = weight
					}
				}
				sum := simd.ExpSumF64Exact(weights, weights, peak)
				for j := range weights {
					weights[j] /= sum
				}
				if saved := geo.savedF64.row(h, i); saved != nil {
					copy(saved, weights)
				}
			}
			// Every query in this tile sees the common key prefix.
			// Append each query's causal suffix in order below.
			packF64AMXPanel(packedWeights, scores, 0, rowTile, common, sk, false)
			for d := 0; d < dk; d += colTile {
				values := packedValues[(kv*dk+d)*sk:]
				bf16amx.TileF64(&packedWeights[0], &values[0], &out[first*geo.dm+h*dk+d], common, geo.dm)
			}
			for r := range rowTile {
				i := first + r
				_, jmax := geo.bounds(i)
				dst := out[i*geo.dm+h*dk:][:dk]
				for j := common; j < jmax; j++ {
					weight := scores[r*sk+j]
					for d, value := range v[j*geo.kvDM+kv*dk:][:dk] {
						dst[d] += weight * value
					}
				}
			}
		}
	})
	return true
}
