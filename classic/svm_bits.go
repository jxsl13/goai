package classic

import (
	"math"
	"math/bits"

	"github.com/jxsl13/goai/internal/simd"
)

// Binary features have only d+1 possible squared distances or dot
// products. Store the exact kernel values once per model. The row
// populations are only needed for dot products.
type svcBinary struct {
	codes []uint64
	words int
	norms []int32
	table []float64
}

func newSVCBinary(m *SVC, x [][]float64) *svcBinary {
	if m.forceScalarRBF || len(x) < 128 {
		return nil
	}
	codes := packBinaryRows(x)
	if codes == nil {
		return nil
	}
	p := &svcBinary{codes: codes, words: len(codes) / len(x), table: make([]float64, len(x[0])+1)}
	if m.cfg.kernel != SVMKernelRBF {
		p.norms = make([]int32, len(x))
		for i := range x {
			p.norms[i] = binaryPopulation(p.row(i))
		}
	}
	for i := range p.table {
		v := float64(i)
		switch m.cfg.kernel {
		case SVMKernelRBF:
			v = math.Exp(-m.gammaVal * v)
		case SVMKernelPoly:
			v = svcPolynomialPower(m.gammaVal*v+m.cfg.coef0, m.cfg.degree)
		}
		p.table[i] = v
	}
	return p
}

// Keep only the support rows after training. The full index can be
// transferred without copying if every point is a support vector.
func (p *svcBinary) supports(alpha []float64, count int) *svcBinary {
	if p == nil || count < 8 {
		return nil
	}
	if count == len(alpha) {
		return p
	}
	out := &svcBinary{codes: make([]uint64, count*p.words), words: p.words, table: p.table}
	if p.norms != nil {
		out.norms = make([]int32, count)
	}
	j := 0
	for i, a := range alpha {
		if a > 0 {
			copy(out.row(j), p.row(i))
			if p.norms != nil {
				out.norms[j] = p.norms[i]
			}
			j++
		}
	}
	return out
}

func (p *svcBinary) row(i int) []uint64 { return p.codes[i*p.words:][:p.words] }

func binaryPopulation(row []uint64) int32 {
	var sum int32
	for _, word := range row {
		sum += int32(bits.OnesCount64(word))
	}
	return sum
}

// x·y = (|x| + |y| - Hamming(x,y))/2 for binary coordinates.
func (p *svcBinary) indices(dst []int32, q []uint64, norm int32, start int) {
	binaryCounts(dst, p.codes[start*p.words:], q)
	if p.norms != nil {
		norms := p.norms[start:][:len(dst)]
		for i, h := range dst {
			dst[i] = (norm + norms[i] - h) / 2
		}
	}
}

func (p *svcBinary) column(dst []float64, i int, gamma float64) {
	var buf [512]int32
	var norm int32
	if p.norms != nil {
		norm = p.norms[i]
	}
	q := p.row(i)
	for start := 0; start < len(dst); start += len(buf) {
		indices := buf[:min(len(buf), len(dst)-start)]
		p.indices(indices, q, norm, start)
		out := dst[start:][:len(indices)]
		if svcVectorExp && p.norms == nil {
			for j, id := range indices {
				out[j] = float64(id)
			}
		} else {
			for j, id := range indices {
				out[j] = p.table[id]
			}
		}
	}
	// Experimental SIMD training uses a different exponential from
	// prediction. Preserve the same vector groups and scalar tails as
	// fillColumn so the optimizer follows the same sequence of steps.
	if svcVectorExp && p.norms == nil {
		workers := max(1, svcBandWorkers(len(dst), len(p.table)-1, classicBandGrain))
		chunk := (len(dst) + workers - 1) / workers
		for lo := 0; lo < len(dst); lo += chunk {
			band := dst[lo:min(lo+chunk, len(dst))]
			simd.ExpScaledF64(band, band, -gamma)
		}
	}
}

// Keep support order, including for the final partial block. Use the
// general path for contiguous runs of nonbinary queries.
func (m *SVC) scoreBinary(out []float64, x [][]float64) {
	p := m.binary
	var query [binaryMaxFeatures / 64]uint64
	var buf [512]int32
	q := query[:p.words]
	for i := 0; i < len(x); i++ {
		if !packBinary(q, x[i]) {
			start := i
			for i++; i < len(x) && !packBinary(q, x[i]); i++ {
			}
			m.scoreBatch(out[start:i], x[start:i])
			if i == len(x) {
				return
			}
		}
		var norm int32
		if p.norms != nil {
			norm = binaryPopulation(q)
		}
		score := m.b
		for start := 0; start < len(m.sv); start += len(buf) {
			indices := buf[:min(len(buf), len(m.sv)-start)]
			p.indices(indices, q, norm, start)
			weights := m.dualCoef[start:][:len(indices)]
			for j, id := range indices {
				score += weights[j] * p.table[id]
			}
		}
		out[i] = score
	}
}
