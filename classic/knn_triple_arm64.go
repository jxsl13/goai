//go:build darwin && !purego

package classic

//go:noescape
func knnDotThree(dst *int32, codes, queries *uint32, norms *int32, groups, tiles int, minima *[3][knnTile]int32)

func (p *packedKNN) useTriples() bool { return p.groups >= 4 && len(p.order) >= 512 }

// nearestThree shares a scan only when all three projections cover
// a dense region. Otherwise let the individual queries prune separately.
// Each complete tile supplies 16 distinct witnesses for each query.
// Score the partial tile last so padding never affects a radius bound.
func (p *packedKNN) nearestThree(rows [][]float64, s *knnScratch) bool {
	var codes [3 * knnMaxFeatures / 4]uint32
	var norms [3]int32
	var margins [3]float64
	n := len(p.order) / knnTile * knnTile
	for i := range 3 {
		norm, pos, margin, ok := p.encodeQuery(rows[i], codes[i*p.groups:(i+1)*p.groups])
		if !ok || margin > 64 {
			return false
		}
		if !p.broadScan(p.bin(pos), n) {
			return false
		}
		norms[i], margins[i] = norm, margin
		s.triple[i].reset(p.k)
	}
	size := min(n, knnScoreBlock)
	if cap(s.packedScores) < 3*size {
		s.packedScores = make([]int32, 3*size)
	}
	for lo := 0; lo < n; lo += size {
		count := min(size, n-lo)
		scores := s.packedScores[:3*count]
		var mins [3][knnTile]int32
		knnDotThree(&scores[0], &p.codes[lo*p.groups], &codes[0], &p.norms[lo], p.groups, count/knnTile, &mins)
		for i := range 3 {
			p.verifyScores(rows[i], &s.triple[i], norms[i], margins[i], lo, scores[i*count:(i+1)*count], &mins[i])
		}
	}
	for i := range 3 {
		p.scan(rows[i], codes[i*p.groups:(i+1)*p.groups], norms[i], margins[i], n, len(p.order), &s.triple[i])
	}
	return true
}
