package classic

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"testing"
)

func forestQualityCases() []sparseForestCase {
	var cases []sparseForestCase
	for _, tc := range sparseForestCases {
		for _, mult := range []int{1, 2, 4} {
			if mult > 1 && (tc.features != 0 || tc.draws == 0) {
				continue
			}
			c := tc
			c.features = mult * resolveMaxFeatures(tc.features, tc.d, false)
			cases = append(cases, c)
		}
	}
	return cases
}

func BenchmarkForestCandidates(b *testing.B) {
	for _, tc := range forestQualityCases() {
		x, y, _, _ := tc.data()
		csr := olsCSR(x)
		b.Run(fmt.Sprintf("%s/%d", tc.name, tc.features), func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().FitCSR(csr, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Export the complete forest and predictions for a byte comparison
// across revisions. Training features come from TestExportCSRForest.
func TestExportForestCandidates(t *testing.T) {
	dir := os.Getenv("GOAI_FOREST_CANDIDATES")
	if dir == "" {
		t.Skip("set GOAI_FOREST_CANDIDATES to export")
	}
	for _, tc := range forestQualityCases() {
		x, y, q, _ := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		for _, seed := range []int64{17, 23, 41, 73, 137} {
			m := tc.model()
			m.cfg.seed = seed
			if err := m.FitCSR(train, y); err != nil {
				t.Fatal(err)
			}
			pred, err := m.PredictCSR(query)
			if err != nil {
				t.Fatal(err)
			}
			dense, err := m.Predict(q)
			if err != nil || !slices.Equal(dense, pred) {
				t.Fatal("prediction mismatch", err)
			}
			name := fmt.Sprintf("%s-%d-%d.bin", tc.name, tc.features, seed)
			f, err := os.Create(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			write := func(v any) {
				if err := binary.Write(f, binary.LittleEndian, v); err != nil {
					t.Fatal(err)
				}
			}
			write([]int64{int64(len(m.trees.nodes)), int64(m.trees.depth)})
			for _, a := range [][]int{pred, m.trees.roots} {
				for _, v := range a {
					write(int64(v))
				}
			}
			for _, node := range m.trees.nodes {
				write(node.value)
				write(node.left)
				write(node.feature)
			}
			if err := f.Close(); err != nil {
				t.Fatal(err)
			}
		}
	}
}
