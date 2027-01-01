//go:build !purego

package classic

import (
	"math"
	"testing"
)

func TestGMMPackEightPairs(t *testing.T) {
	for d := 3; d <= 131; d++ {
		rows := make([][]float64, 8)
		for i := range rows {
			rows[i] = make([]float64, d+1)[1:]
			for j := range rows[i] {
				rows[i][j] = float64(1000*i + j)
			}
			rows[i][0] = math.Copysign(0, -1)
		}
		n := 8 * (d &^ 1)
		out := make([]float64, n+2)
		out[0], out[n+1] = 11, 13
		gmmPack8(&out[1], &rows[0], d/2)
		if out[0] != 11 || out[n+1] != 13 {
			t.Fatalf("width %d overrun", d)
		}
		for index, v := range out[1 : n+1] {
			if math.Float64bits(v) != math.Float64bits(rows[index%8][index/8]) {
				t.Fatalf("width %d index %d", d, index)
			}
		}
	}
}

func TestGMMCSRPanel(t *testing.T) {
	for k := 3; k <= 8; k++ {
		for _, d := range []int{1, 2, 7, 32, 129, 4096} {
			m := NewGaussianMixture(WithGMMComponents(k))
			m.nFeat = d
			m.initParameters(k, d)
			m.invCov = gmmRows(k, d)
			zero, logW := make([]float64, k), make([]float64, k)
			for c := range k {
				for j := range d {
					m.Means[c][j] = float64((j+c)%31+1) / 7
					m.invCov[c][j] = float64((2*j+c)%17+1) / 3
				}
				zero[c] = gmmZeroQuad(m.Means[c], m.invCov[c])
				logW[c] = math.Log(float64(c + 1))
				m.logDetHalf[c] = float64(c) / 11
			}
			dlog := float64(d) * 1.8378770664093453
			panel := m.csrPanel(8*d, zero, logW, dlog)
			if panel == nil {
				t.Fatalf("missing panel for %d x %d", k, d)
			}
			q := csrRow{}
			got, want := make([]float64, k), make([]float64, k)
			if gmmPanelJoint(got, panel.tile, q) {
				t.Fatal("empty row")
			}
			for j := range d {
				if j%3 == 0 || j == d-1 {
					q.cols = append(q.cols, j)
					q.vals = append(q.vals, -float64(j+1)/13)
				}
			}
			m.scalarJoint(want, q, zero, logW, dlog)
			if !gmmPanelJoint(got, panel.tile, q) {
				t.Fatal("unexpected replay")
			}
			for c, v := range got {
				if v != want[c] {
					t.Fatalf("k=%d d=%d component=%d got %.17g want %.17g", k, d, c, v, want[c])
				}
			}
			// The final component's exact match must trigger a replay even
			// when it is the only lane below the cancellation threshold.
			q.cols = make([]int, d)
			for j := range d {
				q.cols[j] = j
			}
			q.vals = m.Means[k-1]
			if gmmPanelJoint(got, panel.tile, q) {
				t.Fatal("missing cancellation replay")
			}
			putGMMScratch(panel)
		}
	}
}
