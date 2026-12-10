//go:build goexperiment.simd && (arm64 || amd64)

package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/simd"
)

const (
	groupedDecodeTile     = 64
	maxGroupedDecodeWidth = 4 * groupedDecodeTile
)

// groupedDecodeF32 processes query heads sharing one key/value head.
// Scores retain dot4's four feature accumulators and its pairwise reduction.
// The value sum for each feature still advances in ascending key order.
func groupedDecodeF32(q, k, v, out []float32, g mhaGeo, pack packDecodeKeys) bool {
	if !groupedDecodeAvailable || g.sq != 1 || g.dk <= 0 || g.dk > maxGroupedDecodeWidth || g.dk%groupedDecodeTile != 0 {
		return false
	}
	start, end := g.bounds(0)
	keys := end - start
	if keys <= 0 {
		return false
	}
	// Pairs cover groups that cannot be partitioned into fours. With long
	// rows on arm64 they can also use otherwise idle workers.
	groupSize := 4
	if runtime.GOARCH == "arm64" && (g.rep%4 != 0 || g.dk >= 128 && keys >= 2048 && g.heads/2 <= runtime.GOMAXPROCS(0)) {
		groupSize = 2
	}
	if g.rep%groupSize != 0 {
		return false
	}
	groups := g.heads / groupSize
	// Wide AVX2 heads benefit from grouping when the groups fill the worker budget.
	// Otherwise the ordinary kernel can distribute individual heads to more workers.
	if runtime.GOARCH == "amd64" && g.dk > groupedDecodeTile && groups < runtime.GOMAXPROCS(0) {
		return false
	}
	var blocks [][]float32
	if pack != nil && start == 0 && keys >= 2048 && g.kvDM >= 2048 {
		blocks = pack(k, g)
	}
	work := func(lo, hi int) {
		var small [4 * 32]float64
		var scores []float64
		if groupSize*keys <= len(small) {
			scores = small[:groupSize*keys]
		} else {
			// Leave room for subsequent decode steps in the pooled score buffer.
			scoreRows := (keys + 63) &^ 63
			scratch := getF64(groupSize * scoreRows)
			defer putF64(scratch)
			scores = *scratch
		}
		var queries [4][maxGroupedDecodeWidth]float64
		for group := lo; group < hi; group++ {
			head := groupSize * group
			kvHead := head / g.rep
			rowBase := kvHead*g.dk + start*g.kvDM
			for r := range groupSize {
				widen(queries[r][:g.dk], q[(head+r)*g.dk:][:g.dk])
			}
			top := [4]float64{math.Inf(-1), math.Inf(-1), math.Inf(-1), math.Inf(-1)}
			record := func(key int, dots []float64) {
				for r, score := range dots {
					score *= g.scale
					if g.slopes != nil {
						score += g.slopes[head+r] * float64(start+key-g.off)
					}
					scores[r*keys+key] = score
					if score > top[r] {
						top[r] = score
					}
				}
			}
			offset := 0
			for offset < keys {
				data, rows := k, keys
				kbase, stride := rowBase, g.kvDM
				if blocks != nil {
					data, rows = blocks[offset/decodeKeyBlockRows], min(decodeKeyBlockRows, keys-offset)
					kbase, stride = kvHead*decodeKeyBlockRows*g.dk, g.dk
				}
				key := 0
				for ; key+1 < rows; key += 2 {
					first := data[kbase+key*stride:][:g.dk]
					second := data[kbase+(key+1)*stride:][:g.dk]
					if groupSize == 2 {
						dots := groupedDecodeTwoByTwo(&queries, first, second)
						record(offset+key, dots[:2])
						record(offset+key+1, dots[2:])
					} else {
						x, y := groupedDecodeScoresPair(&queries, first, second)
						record(offset+key, x[:])
						record(offset+key+1, y[:])
					}
				}
				if key < rows {
					dots := groupedDecodeScores(&queries, data[kbase+key*stride:][:g.dk])
					record(offset+key, dots[:groupSize])
				}
				offset += rows
			}
			for r, m := range top[:groupSize] {
				row := scores[r*keys:][:keys]
				sum := simd.ExpSumF64(row, row, m)
				for key := range row {
					row[key] /= sum
				}
			}
			dst := out[head*g.dk:][:groupSize*g.dk]
			if groupSize == 2 {
				groupedDecodeTwoValues(dst, scores, v[rowBase:], keys, g.kvDM)
			} else {
				groupedDecodeValues(dst, scores, v[rowBase:], keys, g.kvDM)
			}
		}
	}
	// Below two workers' worth of arithmetic, the scheduler also runs
	// inline. Skip its bookkeeping until it can use a second worker.
	if g.heads*keys*g.dk < 2*parWorkPerWorker {
		work(0, groups)
	} else {
		parallelWork(groups, groupSize*keys*g.dk, work)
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

func groupedDecodeScores(q *[4][maxGroupedDecodeWidth]float64, k []float32) [4]float64 {
	var a, b, c, d decodeVec
	for base := 0; base < len(k); base += groupedDecodeTile {
		kRow := (*[groupedDecodeTile]float32)(k[base:])
		q0 := (*[groupedDecodeTile]float64)(q[0][base:])
		q1 := (*[groupedDecodeTile]float64)(q[1][base:])
		q2 := (*[groupedDecodeTile]float64)(q[2][base:])
		q3 := (*[groupedDecodeTile]float64)(q[3][base:])
		for i := 0; i < groupedDecodeTile; i += 4 {
			key := decodeLoadF32(kRow[i:])
			a = key.productAdd(decodeLoadF64(q0[i:]), a)
			b = key.productAdd(decodeLoadF64(q1[i:]), b)
			c = key.productAdd(decodeLoadF64(q2[i:]), c)
			d = key.productAdd(decodeLoadF64(q3[i:]), d)
		}
	}
	return decodeSums(a, b, c, d)
}

// Two key scores share each query load while retaining separate dot4 accumulators.
func groupedDecodeScoresPair(q *[4][maxGroupedDecodeWidth]float64, ka, kb []float32) ([4]float64, [4]float64) {
	var a0, a1, b0, b1, c0, c1, d0, d1 decodeVec
	for base := 0; base < len(ka); base += groupedDecodeTile {
		kaRow := (*[groupedDecodeTile]float32)(ka[base:])
		kbRow := (*[groupedDecodeTile]float32)(kb[base:])
		q0 := (*[groupedDecodeTile]float64)(q[0][base:])
		q1 := (*[groupedDecodeTile]float64)(q[1][base:])
		q2 := (*[groupedDecodeTile]float64)(q[2][base:])
		q3 := (*[groupedDecodeTile]float64)(q[3][base:])
		for i := 0; i < groupedDecodeTile; i += 4 {
			kaVec, kbVec := decodeLoadF32(kaRow[i:]), decodeLoadF32(kbRow[i:])
			a, b := decodeLoadF64(q0[i:]), decodeLoadF64(q1[i:])
			c, d := decodeLoadF64(q2[i:]), decodeLoadF64(q3[i:])
			a0 = kaVec.productAdd(a, a0)
			a1 = kbVec.productAdd(a, a1)
			b0 = kaVec.productAdd(b, b0)
			b1 = kbVec.productAdd(b, b1)
			c0 = kaVec.productAdd(c, c0)
			c1 = kbVec.productAdd(c, c1)
			d0 = kaVec.productAdd(d, d0)
			d1 = kbVec.productAdd(d, d1)
		}
	}
	return decodeSums(a0, b0, c0, d0), decodeSums(a1, b1, c1, d1)
}

// Accumulate two feature vectors per key so the four head weights can be
// reused. Each feature still sums its contributions in ascending key order.
func groupedDecodeValues(out []float32, scores []float64, v []float32, keys, stride int) {
	p0, p1 := scores[:keys], scores[keys:2*keys]
	p2, p3 := scores[2*keys:3*keys], scores[3*keys:4*keys]
	width := len(out) / 4
	for i := 0; i < width; i += 8 {
		var a0, a1, b0, b1, c0, c1, d0, d1 decodeVec
		for j := range p0 {
			row := v[j*stride+i:][:8]
			lo, hi := decodeLoadF32(row[:4]), decodeLoadF32(row[4:])
			wa, wb := decodeBroadcast(p0[j]), decodeBroadcast(p1[j])
			wc, wd := decodeBroadcast(p2[j]), decodeBroadcast(p3[j])
			a0 = lo.productAdd(wa, a0)
			a1 = hi.productAdd(wa, a1)
			b0 = lo.productAdd(wb, b0)
			b1 = hi.productAdd(wb, b1)
			c0 = lo.productAdd(wc, c0)
			c1 = hi.productAdd(wc, c1)
			d0 = lo.productAdd(wd, d0)
			d1 = hi.productAdd(wd, d1)
		}
		a0.store(out[i:])
		a1.store(out[i+4:])
		b0.store(out[width+i:])
		b1.store(out[width+i+4:])
		c0.store(out[2*width+i:])
		c1.store(out[2*width+i+4:])
		d0.store(out[3*width+i:])
		d1.store(out[3*width+i+4:])
	}
}

// groupedDecodeTwoByTwo returns the scores of both heads for each key.
func groupedDecodeTwoByTwo(q *[4][maxGroupedDecodeWidth]float64, ka, kb []float32) [4]float64 {
	var a0, a1, b0, b1 decodeVec
	for base := 0; base < len(ka); base += groupedDecodeTile {
		kaRow := (*[groupedDecodeTile]float32)(ka[base:])
		kbRow := (*[groupedDecodeTile]float32)(kb[base:])
		q0 := (*[groupedDecodeTile]float64)(q[0][base:])
		q1 := (*[groupedDecodeTile]float64)(q[1][base:])
		for i := 0; i < groupedDecodeTile; i += 4 {
			kaVec, kbVec := decodeLoadF32(kaRow[i:]), decodeLoadF32(kbRow[i:])
			a, b := decodeLoadF64(q0[i:]), decodeLoadF64(q1[i:])
			a0 = kaVec.productAdd(a, a0)
			a1 = kbVec.productAdd(a, a1)
			b0 = kaVec.productAdd(b, b0)
			b1 = kbVec.productAdd(b, b1)
		}
	}
	return decodeSums(a0, b0, a1, b1)
}

func groupedDecodeTwoValues(out []float32, scores []float64, v []float32, keys, stride int) {
	p0, p1 := scores[:keys], scores[keys:2*keys]
	width := len(out) / 2
	// Wide KV rows can put consecutive values for one head on different pages.
	// Reuse a short span of those pages across all feature tiles before advancing.
	block := keys
	if stride >= 2048 && keys >= 1024 {
		block = 32
	}
	var partial [maxGroupedDecodeWidth / 16][8]decodeVec
	for first := 0; first < keys; first += block {
		end := min(first+block, keys)
		for i := 0; i < width; i += 16 {
			var a0, a1, a2, a3, b0, b1, b2, b3 decodeVec
			if first != 0 {
				saved := &partial[i/16]
				a0, a1, a2, a3 = saved[0], saved[1], saved[2], saved[3]
				b0, b1, b2, b3 = saved[4], saved[5], saved[6], saved[7]
			}
			for j := first; j < end; j++ {
				row := v[j*stride+i:][:16]
				wa, wb := decodeBroadcast(p0[j]), decodeBroadcast(p1[j])
				x0 := decodeLoadF32(row)
				a0 = x0.productAdd(wa, a0)
				b0 = x0.productAdd(wb, b0)
				x1 := decodeLoadF32(row[4:])
				a1 = x1.productAdd(wa, a1)
				b1 = x1.productAdd(wb, b1)
				x2 := decodeLoadF32(row[8:])
				a2 = x2.productAdd(wa, a2)
				b2 = x2.productAdd(wb, b2)
				x3 := decodeLoadF32(row[12:])
				a3 = x3.productAdd(wa, a3)
				b3 = x3.productAdd(wb, b3)
			}
			if end < keys {
				partial[i/16] = [8]decodeVec{a0, a1, a2, a3, b0, b1, b2, b3}
				continue
			}
			a0.store(out[i:])
			a1.store(out[i+4:])
			a2.store(out[i+8:])
			a3.store(out[i+12:])
			b0.store(out[width+i:])
			b1.store(out[width+i+4:])
			b2.store(out[width+i+8:])
			b3.store(out[width+i+12:])
		}
	}
}
