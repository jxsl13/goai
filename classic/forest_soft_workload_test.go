package classic

import (
	"fmt"
	"os"
	"slices"
	"testing"
)

func BenchmarkForestSoft(b *testing.B) {
	for _, tc := range sparseForestCases {
		x, y, q, _ := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		m := tc.model()
		WithForestSoftVoting()(&m.cfg)
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.FitCSR(train, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		if err := m.FitCSR(train, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/predict", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictCSR(query); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportForestSoft(t *testing.T) {
	path := os.Getenv("GOAI_SOFT_FOREST")
	if path == "" {
		t.Skip("set GOAI_SOFT_FOREST for accuracy measurements")
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	fmt.Fprintln(f, "case,features,seed,hard,soft,mixed_leaves,masses")
	for _, tc := range sparseForestCases {
		x, y, q, z := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		for _, seed := range []int64{17, 23, 41, 73, 137} {
			m := tc.model()
			m.cfg.seed = seed
			if err := m.FitCSR(train, y); err != nil {
				t.Fatal(err)
			}
			hard, err := m.PredictCSR(query)
			if err != nil {
				t.Fatal(err)
			}
			nodes := m.trees.nodes
			WithForestSoftVoting()(&m.cfg)
			if err := m.FitCSR(train, y); err != nil {
				t.Fatal(err)
			}
			soft, err := m.PredictCSR(query)
			if err != nil {
				t.Fatal(err)
			}
			dense, err := m.Predict(q)
			if err != nil || !slices.Equal(dense, soft) {
				t.Fatalf("%s prediction mismatch", tc.name)
			}
			if len(nodes) != len(m.trees.nodes) {
				t.Fatal("different tree sizes")
			}
			for i, node := range nodes {
				got := m.trees.nodes[i]
				if node.left != got.left || node.feature != got.feature || node.left != 0 && node.value != got.value {
					t.Fatal("changed split")
				}
			}
			var leaves, masses int
			for _, v := range m.trees.soft {
				leaves += len(v.ends)
				masses += len(v.mass)
			}
			if _, err := fmt.Fprintf(f, "%s,%d,%d,%.10f,%.10f,%d,%d\n", tc.name, resolveMaxFeatures(tc.features, tc.d, false), seed, treeAccuracyInt(hard, z), treeAccuracyInt(soft, z), leaves, masses); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// Compare the cost of one fit plus a full held-out batch when
// majority voting uses more candidate features for accuracy.
func BenchmarkForestVotingCycle(b *testing.B) {
	for _, tc := range sparseForestCases {
		if tc.name == "control" || tc.features != 0 {
			continue
		}
		x, y, q, _ := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		for _, mode := range []string{"majority", "soft", "double", "quadruple"} {
			m := tc.model()
			switch mode {
			case "soft":
				WithForestSoftVoting()(&m.cfg)
			case "double":
				m.cfg.maxFeatures = 2 * resolveMaxFeatures(0, tc.d, false)
			case "quadruple":
				m.cfg.maxFeatures = 4 * resolveMaxFeatures(0, tc.d, false)
			}
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				for b.Loop() {
					if err := m.FitCSR(train, y); err != nil {
						b.Fatal(err)
					}
					if _, err := m.PredictCSR(query); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
