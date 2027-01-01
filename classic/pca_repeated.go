package classic

import "math"

// A group of m identical centered columns is one column scaled by sqrt(m)
// in an orthonormal basis. Sign reversals use the same basis with flipped
// entries. The remaining m-1 directions have zero variance.
type pcaGroup struct {
	first, count int
	scale        float64
}

type pcaMember struct {
	group int
	sign  float64
}

func (p *PCA) fitRepeated(x [][]float64, k int) bool {
	var storage [pcaTallLimit]pcaGroup
	groups, members := p.repeatedGroups(x, storage[:], len(x)/2)
	if len(groups) == 0 {
		return false
	}
	cov, mismatch := p.repeatedCovariance(x, groups, members)
	// A mismatching row can distinguish otherwise identical signatures.
	// Retry once, bounding the cost on inputs with many collisions.
	if mismatch >= 0 {
		clear(storage[:])
		groups, members = p.repeatedGroups(x, storage[:], mismatch)
		if len(groups) == 0 {
			return false
		}
		cov, _ = p.repeatedCovariance(x, groups, members)
	}
	if cov == nil {
		return false
	}
	vals, vecs := pcaFromLower(cov, len(x), min(k, len(groups)))
	p.expandGroups(k, groups, members, vals, vecs)
	return true
}

func (p *PCA) repeatedGroups(x [][]float64, groups []pcaGroup, probe int) ([]pcaGroup, []pcaMember) {
	n, d := len(x), len(p.Mean)
	limit := min(pcaTallLimit, d/2, n)
	// A small bit set gives a lower bound on the number of groups.
	// Avoid allocating a grouping table for ordinary dense data.
	var seen [8]uint64
	distinct := 0
	for j, m := range p.Mean {
		b := math.Float64bits(math.Abs(x[0][j]-m)) * 0x9e3779b97f4a7c15 >> 55
		mask := uint64(1) << (b % 64)
		if seen[b/64]&mask == 0 {
			seen[b/64] |= mask
			distinct++
			if distinct > limit {
				return nil, nil
			}
		}
	}

	index := make(map[[3]float64]int)
	members := make([]pcaMember, d)
	for j, m := range p.Mean {
		key := [3]float64{x[0][j] - m, x[probe][j] - m, x[n-1][j] - m}
		sign := 1.
		for _, v := range key {
			if v != 0 {
				if v < 0 {
					sign = -1
					for i := range key {
						key[i] = -key[i]
					}
				}
				break
			}
		}
		g, ok := index[key]
		if !ok {
			g = len(index)
			if g >= limit {
				return nil, nil
			}
			index[key] = g
			groups[g].first = j
		}
		groups[g].count++
		members[j] = pcaMember{g, sign}
	}
	r := len(index)
	for i := range r {
		groups[i].scale = math.Sqrt(float64(groups[i].count))
	}
	return groups[:r], members
}

func (p *PCA) repeatedCovariance(x [][]float64, groups []pcaGroup, members []pcaMember) ([][]float64, int) {
	n, r := len(x), len(groups)
	// Three samples only propose groups. Verify every centered value
	// before making any change to the result. Return the first mismatching
	// row so the caller can refine the groups.
	stride := (r + 3) &^ 3
	data := make([]float64, stride*r)
	var block [4][pcaTallLimit]float64
	for i, row := range x {
		v := &block[i%4]
		for g, group := range groups {
			j := group.first
			v[g] = (row[j] - p.Mean[j]) * members[j].sign
		}
		for j, member := range members {
			if row[j]-p.Mean[j] != member.sign*v[member.group] {
				return nil, i
			}
		}
		for g := range r {
			v[g] *= groups[g].scale
		}
		if i%4 == 3 {
			pcaAccumulate(data, stride, &block, 0, r)
		}
	}
	cov := make([][]float64, r)
	for i := range cov {
		cov[i] = data[i*stride:][:r:r]
		for a := range n % 4 {
			for j := 0; j <= i; j++ {
				cov[i][j] += block[a][i] * block[a][j]
			}
		}
		if math.IsInf(cov[i][i], 0) || math.IsNaN(cov[i][i]) {
			return nil, -1
		}
	}
	return cov, -1
}

func (p *PCA) expandGroups(k int, groups []pcaGroup, members []pcaMember, vals []float64, vecs [][]float64) {
	d, r := len(members), len(groups)
	p.ExplainedVariance = make([]float64, k)
	p.Components = make([][]float64, k)
	out := make([]float64, d*k)
	for i := range k {
		p.Components[i] = out[i*d:][:d:d]
	}
	for i, v := range vecs {
		p.ExplainedVariance[i] = max(0, vals[i])
		for g := range v {
			v[g] /= groups[g].scale
		}
		dst := p.Components[i]
		for j, member := range members {
			dst[j] = member.sign * v[member.group]
		}
	}
	// Complete the basis with signed Helmert contrasts. A contrast on
	// t+1 members has t equal coefficients and one coefficient of -t
	// before normalization, so it is orthogonal to the group direction
	// and every earlier contrast in that group.
	if k > r {
		next := r
		for g, group := range groups {
			if group.count < 2 {
				continue
			}
			t := 0
			for j, member := range members {
				if member.group != g {
					continue
				}
				if t > 0 {
					dst := p.Components[next]
					scale := 1 / math.Sqrt(float64(t)*float64(t+1))
					for a, prev := range members[:j] {
						if prev.group == g {
							dst[a] = prev.sign * scale
						}
					}
					dst[j] = -member.sign * float64(t) * scale
					next++
					if next == k {
						return
					}
				}
				t++
			}
		}
	}
}
