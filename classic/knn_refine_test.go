package classic

import (
	"math"
	"slices"
	"testing"
)

// Quantization reverses the order of these points. The true winner
// must be found in the second pass even when the first fills the heap.
func TestKNNRefineReplacement(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed scoring")
	}
	const d = 256
	q := make([]float64, d)
	x := make([][]float64, 2*knnTile)
	for i := range x {
		x[i] = make([]float64, d)
		x[i][0] = 1.49
	}
	x[knnTile][0], x[knnTile][1] = .51, .51
	p := &packedKNN{points: x, scale: 1, center: make([]float64, d), direction: make([]float64, d), groups: d / 4, order: make([]int, len(x)), codes: make([]knnWord, len(x)*d/4), norms: make([]int32, len(x))}
	for i := range p.order {
		p.order[i] = i
	}
	p.maxError = math.Sqrt(p.packRows(0, len(x)))
	codes := make([]knnWord, p.groups)
	norm, _, margin, ok := p.encodeQuery(q, codes)
	if !ok {
		t.Fatal("query encoding failed")
	}
	scores := make([]int32, len(x))
	var mins [knnTile]int32
	knnBlockScores(scores, p.codes, codes, p.norms, &mins)
	if scores[knnTile] <= slices.Max(mins[:]) {
		t.Fatal("expected true winner outside initial cutoff")
	}
	for k := 1; k <= knnTile; k++ {
		p.k = k
		var h knnHeap
		h.reset(k)
		p.verifyScores(q, &h, norm, margin, 0, scores, &mins)
		got, want := h.ranked(), nearest(x, q, knnConfig{k: k, metric: KNNEuclidean})
		if !slices.Equal(got, want) {
			t.Fatalf("k=%d got %v want %v", k, got, want)
		}
	}
}

func TestKNNQueryPacking(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires packed scoring")
	}
	for _, d := range []int{31, 32, 33, 63, 64, 127, 128, 255, 256, 784, 1024} {
		x, _ := knnGeometryData(515, d, "uniform")
		p := buildPackedIndex(x, 1)
		if p == nil {
			t.Fatalf("missing index d=%d", d)
		}
		buf := make([]knnWord, p.groups+2)
		buf[0], buf[len(buf)-1] = 17, 31
		for _, shift := range []float64{0, .5, -.5, 1.5, -1.5, 64, -64, 128, -129, 131, -132, 512} {
			q := slices.Clone(x[0])
			for j := 0; j < d; j += 7 {
				q[j] = p.center[j] + shift/p.scale
			}
			codes := buf[1 : len(buf)-1]
			norm, pos, margin, ok := p.encodeQuery(q, codes)
			if !ok || buf[0] != 17 || buf[len(buf)-1] != 31 {
				t.Fatalf("encoder bounds d=%d", d)
			}
			var expected int32
			var errSq, proj float64
			for j, v := range q {
				delta := v - p.center[j]
				b, e := knnByte(delta * p.scale)
				lane := j % 4
				if knnReverseQuery {
					lane = 3 - lane
				}
				if got := byte(codes[j/4] >> uint(lane*knnLaneBits)); got != b {
					t.Fatalf("d=%d shift=%g index=%d got %d want %d", d, shift, j, got, b)
				}
				expected += int32(b) * int32(b)
				errSq += e * e
				proj += delta * p.direction[j]
			}
			wantMargin := math.Sqrt(errSq) + p.maxError + pruneSlack
			if norm != expected || !(math.Abs(margin-wantMargin) <= 1e-12*wantMargin) || !(math.Abs(pos-proj*p.scale) < pruneSlack) {
				t.Fatalf("d=%d shift=%g norm %d/%d margin %g/%g projection %g/%g", d, shift, norm, expected, margin, wantMargin, pos, proj*p.scale)
			}
		}
		for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN(), math.MaxFloat64} {
			q := slices.Clone(x[0])
			for _, j := range []int{0, 7, 15, d - 1} {
				q[j] = v
				if _, _, _, ok := p.encodeQuery(q, buf[1:len(buf)-1]); ok {
					t.Fatalf("accepted %g at index %d", v, j)
				}
				q[j] = x[0][j]
			}
		}
	}
}
