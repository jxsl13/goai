//go:build goexperiment.simd && (arm64 || amd64)

package cpu

import (
	"math"

	"github.com/jxsl13/goai/internal/simd"
)

const decodeHeadWidth = 64

// groupedDecodeF32 processes four query heads sharing one key/value head.
// Scores retain dot4's four feature accumulators and its pairwise reduction.
// The value sum for each feature still advances in ascending key order.
func groupedDecodeF32(q, k, v, out []float32, g mhaGeo) bool {
	if !groupedDecodeAvailable || g.sq != 1 || g.dk != decodeHeadWidth || g.rep%4 != 0 {
		return false
	}
	start, end := g.bounds(0)
	keys := end - start
	if keys <= 0 {
		return false
	}
	work := func(lo, hi int) {
		var small [4 * 32]float64
		var scores []float64
		if 4*keys <= len(small) {
			scores = small[:4*keys]
		} else {
			scratch := getF64(4 * keys)
			defer putF64(scratch)
			scores = *scratch
		}
		var queries [4][decodeHeadWidth]float64
		for group := lo; group < hi; group++ {
			head := 4 * group
			kv := (head/g.rep)*g.dk + start*g.kvDM
			for r := range queries {
				widen(queries[r][:], q[(head+r)*g.dk:][:g.dk])
			}
			top := [4]float64{math.Inf(-1), math.Inf(-1), math.Inf(-1), math.Inf(-1)}
			for key := range keys {
				dots := groupedDecodeScores(&queries, k[kv+key*g.kvDM:][:g.dk])
				for r, s := range dots {
					s *= g.scale
					if g.slopes != nil {
						s += g.slopes[head+r] * float64(start+key-g.off)
					}
					scores[r*keys+key] = s
					if s > top[r] {
						top[r] = s
					}
				}
			}
			for r, m := range top {
				row := scores[r*keys:][:keys]
				sum := simd.ExpSumF64(row, row, m)
				for key := range row {
					row[key] /= sum
				}
			}
			groupedDecodeValues(out[head*g.dk:][:4*g.dk], scores, v[kv:], keys, g.kvDM)
		}
	}
	groups := g.heads / 4
	// Below two workers' worth of arithmetic, the scheduler also runs
	// inline. Skip its bookkeeping until it can use a second worker.
	if g.heads*keys*g.dk < 2*parWorkPerWorker {
		work(0, groups)
	} else {
		parallelWork(groups, 4*keys*g.dk, work)
	}
	// Machine instructions can choose different payloads when several NaNs
	// are present. Replay the ordinary kernel for these exceptional outputs.
	for _, value := range out[:g.dm] {
		if value != value {
			return false
		}
	}
	return true
}

func groupedDecodeScores(q *[4][decodeHeadWidth]float64, k []float32) [4]float64 {
	var a, b, c, d decodeVec
	for i := 0; i < decodeHeadWidth; i += 4 {
		key := decodeLoadF32(k[i:])
		a = key.productAdd(decodeLoadF64(q[0][i:]), a)
		b = key.productAdd(decodeLoadF64(q[1][i:]), b)
		c = key.productAdd(decodeLoadF64(q[2][i:]), c)
		d = key.productAdd(decodeLoadF64(q[3][i:]), d)
	}
	return decodeSums(a, b, c, d)
}

func groupedDecodeValues(out []float32, scores []float64, v []float32, keys, stride int) {
	p0, p1 := scores[:keys], scores[keys:2*keys]
	p2, p3 := scores[2*keys:3*keys], scores[3*keys:4*keys]
	for i := 0; i < decodeHeadWidth; i += 4 {
		var a, b, c, d decodeVec
		for j := range p0 {
			value := decodeLoadF32(v[j*stride+i:])
			a = value.productAdd(decodeBroadcast(p0[j]), a)
			b = value.productAdd(decodeBroadcast(p1[j]), b)
			c = value.productAdd(decodeBroadcast(p2[j]), c)
			d = value.productAdd(decodeBroadcast(p3[j]), d)
		}
		a.store(out[i:])
		b.store(out[decodeHeadWidth+i:])
		c.store(out[2*decodeHeadWidth+i:])
		d.store(out[3*decodeHeadWidth+i:])
	}
}
