//go:build darwin && !purego

package classic

import (
	"math"
	"runtime"
	"slices"
)

//go:noescape
func knnCommon16(dst *uint32, row *float64, center, scale, bias float64, blocks int) (norm int32, residual float64)

// Try the widest sampled feature's interval for every coordinate.
// Drop one code at each end of the sampled span as headroom. The
// sample only proposes a scale. Every encoded row is checked below.
func (p *packedKNN) tryCommonIndex(axis int, sampleCenter []float64, sampleScale float64) bool {
	n, d := len(p.points), len(sampleCenter)
	if n < 512 || d < 32 {
		return false
	}
	center := sampleCenter[axis]
	scale := sampleScale * (knnZero - 2) / (knnZero - 1)
	for _, v := range sampleCenter {
		if math.Abs(v-center)*scale > knnZero {
			return false
		}
	}
	// A tight cluster may benefit from a projected scan even if a
	// common range fits. Keep the general index in that case.
	if knnCloseSample(p.points, float64(d)*1024/(scale*scale)) {
		return false
	}
	p.allocate()
	parts := min(runtime.GOMAXPROCS(0), (n+63)/64, (n*d+65535)/65536)
	errors := make([]float64, parts)
	p.fitBands(parts, func(part, begin, end int) {
		var worst float64
		for i := begin; i < end; i++ {
			dst := p.codes[i/knnTile*knnTile*p.groups+i%knnTile:]
			row := p.points[i]
			norm, errSq := knnCommon16(&dst[0], &row[0], center, scale, 0x1.8p52+knnZero, d/16)
			for j := d / 16 * 16; j < d; j++ {
				z := float64((row[j] - center) * scale)
				if !(math.Abs(z) <= knnZero-1) {
					errors[part] = math.Inf(1)
					return
				}
				b, r := packedCoordinate(row[j], center, scale)
				norm += int32(b * b)
				errSq += r * r
				dst[j/4*knnTile] |= b << uint(j%4*knnLaneBits)
			}
			// Round-to-nearest costs at most 1/4 per coordinate. A byte
			// wrap costs at least 255.5², greater than the whole allowance
			// even at 1024 features. NaN and infinity fail the same check.
			if !(errSq <= float64(d)*.25+pruneSlack) {
				errors[part] = math.Inf(1)
				return
			}
			p.norms[i] = norm
			worst = max(worst, errSq)
		}
		errors[part] = worst
	})
	worst := slices.Max(errors)
	if math.IsInf(worst, 1) {
		return false
	}
	p.maxError = math.Sqrt(worst)
	p.scale = scale
	p.center = sampleCenter
	for i := range p.center {
		p.center[i] = center
	}
	p.direction = make([]float64, d)
	p.singleBin()
	return true
}
