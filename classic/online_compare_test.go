package classic

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/tensor"
)

// onlineTree is one fitted scikit-learn tree. Leaves have a left child of -1.
type onlineTree struct {
	Left, Right, Feature []int
	Threshold, Value     []float64
	Class                []int
}

func (t onlineTree) cart(i int) *cartNode {
	if t.Left[i] < 0 {
		if t.Class != nil {
			return &cartNode{leaf: true, predClass: t.Class[i]}
		}
		return &cartNode{leaf: true, value: t.Value[i]}
	}
	return &cartNode{feature: t.Feature[i], threshold: t.Threshold[i], left: t.cart(t.Left[i]), right: t.cart(t.Right[i])}
}

func (t onlineTree) boosted(i int) *gbmNode {
	if t.Left[i] < 0 {
		return &gbmNode{leaf: true, value: t.Value[i]}
	}
	return &gbmNode{feature: t.Feature[i], threshold: t.Threshold[i], left: t.boosted(t.Left[i]), right: t.boosted(t.Right[i])}
}

// TestOnlineCompare times one-row predictions on models that
// internal/benchcompare/online_compare.py fitted with scikit-learn. Every call
// receives a different held-out row, so no branch history repeats from the
// previous request. Reading and converting the models is untimed.
func TestOnlineCompare(t *testing.T) {
	dir := os.Getenv("ONLINE_COMPARE_DIR")
	if dir == "" {
		t.Skip("run via internal/benchcompare/online_compare.py")
	}
	var in struct {
		X, Queries               [][]float64
		Labels                   []int
		Signs, Target            []float64
		Coef                     []float64
		Intercept                float64
		LogitCoef                []float64
		LogitIntercept           float64
		Tree, TreeReg            onlineTree
		Forest, ForestReg        []onlineTree
		Boosted, BoostedReg      []onlineTree
		BoostedInit, BoostedReg0 float64
		LearningRate, Gamma      float64
	}
	raw, err := os.ReadFile(filepath.Join(dir, "models.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		t.Fatal(err)
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	d := len(in.X[0])
	results := map[string][]float64{}

	run := func(name string, value func(q [][]float64) ([]float64, error), call func(q [][]float64) error) {
		q := in.Queries
		var one, batch []int64
		for rep := range 42 {
			start := time.Now()
			for i := range q {
				if err := call(q[i : i+1]); err != nil {
					t.Fatal(err)
				}
			}
			mid := time.Now()
			err := call(q)
			end := time.Now()
			must(err)
			if rep > 0 {
				one, batch = append(one, mid.Sub(start).Nanoseconds()), append(batch, end.Sub(mid).Nanoseconds())
			}
		}
		slices.Sort(one)
		slices.Sort(batch)
		n := float64(len(q))
		fmt.Printf("ONLINE %s %.3f %.3f\n", name, float64(one[len(one)/2])/n, float64(batch[len(batch)/2])/n)
		// Check the one-row path in Python and the batch path against it here.
		all, err := value(q)
		must(err)
		got := make([]float64, len(q))
		for i := range q {
			out, err := value(q[i : i+1])
			must(err)
			got[i] = out[0]
			if math.Abs(all[i]-got[i]) > 1e-12*(1+math.Abs(got[i])) {
				t.Fatalf("%s row %d: batch %v, single %v", name, i, all[i], got[i])
			}
		}
		results[name] = got
	}
	measure := func(name string, f func([][]float64) ([]float64, error)) {
		run(name, f, func(q [][]float64) error { _, err := f(q); return err })
	}
	labels := func(name string, f func([][]float64) ([]int, error)) {
		run(name, func(q [][]float64) ([]float64, error) {
			y, err := f(q)
			out := make([]float64, len(y))
			for i, v := range y {
				out[i] = float64(v)
			}
			return out, err
		}, func(q [][]float64) error { _, err := f(q); return err })
	}

	ols := &LinearRegression{Coef: in.Coef, Intercept: in.Intercept}
	measure("OLS", ols.Predict)

	w, b := tensor.New(tensor.F64, tensor.Shape{d, 2}), tensor.New(tensor.F64, tensor.Shape{2})
	for i, v := range in.LogitCoef {
		w.SetF64(v, i, 1)
	}
	b.SetF64(in.LogitIntercept, 1)
	logit := &SoftmaxRegression{W: w, B: b}
	run("Logistic-proba", func(x [][]float64) ([]float64, error) {
		p, err := logit.PredictProba(x)
		out := make([]float64, len(p))
		for i := range p {
			out[i] = p[i][1]
		}
		return out, err
	}, func(q [][]float64) error { _, err := logit.PredictProba(q); return err })

	nb := NewGaussianNB()
	must(nb.Fit(in.X, in.Labels))
	labels("GaussianNB", nb.Predict)
	knn := NewKNNClassifier(WithKNNK(5))
	must(knn.Fit(in.X, in.Labels))
	labels("KNN-5", knn.Predict)
	svc := NewSVC(WithSVMGamma(in.Gamma), WithSVMTol(1e-6))
	must(svc.Fit(in.X, in.Signs))
	measure("SVC-rbf", svc.DecisionFunction)

	tree := &DecisionTreeClassifier{nodes: compactTree(in.Tree.cart(0), true), classes: []int{0, 1}, nFeature: d}
	labels("Tree", tree.Predict)
	treeReg := &DecisionTreeRegressor{nodes: compactTree(in.TreeReg.cart(0), false), nFeature: d}
	measure("Tree-reg", treeReg.Predict)

	compact := func(ts []onlineTree) *forest {
		out := make([]forestTree, len(ts))
		for i, m := range ts {
			out[i] = compactTree(m.cart(0), m.Class != nil)
		}
		return joinTrees(out)
	}
	forest := &RandomForestClassifier{trees: compact(in.Forest), classes: []int{0, 1}, nFeature: d}
	labels("Forest-100", forest.Predict)
	forestReg := &RandomForestRegressor{trees: compact(in.ForestReg), nFeature: d}
	measure("Forest-reg-100", forestReg.Predict)

	boost := func(ts []onlineTree) []gbmShallow {
		out := make([]*gbmTree, len(ts))
		for i, m := range ts {
			out[i] = &gbmTree{root: m.boosted(0)}
		}
		return packGBM(out, 3, d)
	}
	gb := &GradientBoostingClassifier{fitted: true, nFeat: d, init: in.BoostedInit, packed: boost(in.Boosted)}
	gb.cfg.learningRate = in.LearningRate
	measure("Boosting-proba", gb.PredictProba)
	gr := &GradientBoostingRegressor{fitted: true, nFeat: d, init: in.BoostedReg0, packed: boost(in.BoostedReg)}
	gr.cfg.learningRate = in.LearningRate
	measure("Boosting-reg", gr.Predict)

	raw, err = json.Marshal(results)
	must(err)
	must(os.WriteFile(filepath.Join(dir, "results.json"), raw, 0o600))
}
