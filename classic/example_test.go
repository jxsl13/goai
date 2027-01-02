package classic_test

import (
	"fmt"

	"github.com/jxsl13/goai/classic"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
)

// --- Level 1: trivial ---------------------------------------------------------

// LinearRegression fits y = coef·x + intercept by ordinary least squares. The
// points lie exactly on y = 2x + 1, so the fit recovers those parameters and
// predicts 9 at x = 4.
func ExampleLinearRegression() {
	var m classic.LinearRegression
	if err := m.Fit([][]float64{{0}, {1}, {2}, {3}}, []float64{1, 3, 5, 7}); err != nil {
		panic(err)
	}
	pred, _ := m.Predict([][]float64{{4}})
	fmt.Printf("coef=%.1f intercept=%.1f pred(4)=%.1f\n", m.Coef[0], m.Intercept, pred[0])
	// Output: coef=2.0 intercept=1.0 pred(4)=9.0
}

// --- Level 2: realistic use case ----------------------------------------------

// KMeans (Lloyd's algorithm) assigns each point to the nearest of the given
// initial centers and iterates. Two tight groups around (0,0) and (5,5) yield the
// obvious clustering: the first two points to cluster 0, the last two to cluster 1.
func ExampleKMeans() {
	x := [][]float64{{0, 0}, {0.2, 0.1}, {5, 5}, {5.1, 4.9}}
	_, labels, err := classic.KMeans(x, [][]float64{{0, 0}, {5, 5}}, 10)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels)
	// Output: [0 0 1 1]
}

// --- Level 3: embedded — variance captured by a component ---------------------

// PCA finds the directions of greatest variance. When every point lies on the line
// y = x, the data is one-dimensional, so the first principal component explains
// 100% of the variance (the second eigenvalue is zero). Using the eigenvalues
// (ExplainedVariance) sidesteps the sign ambiguity of the component vectors.
func ExamplePCA() {
	x := [][]float64{{-2, -2}, {-1, -1}, {0, 0}, {1, 1}, {2, 2}} // all on y = x

	var p classic.PCA
	if err := p.Fit(x, 2); err != nil {
		panic(err)
	}
	ratio := p.ExplainedVariance[0] / (p.ExplainedVariance[0] + p.ExplainedVariance[1])
	fmt.Printf("first component explains %.0f%% of variance\n", ratio*100)
	// Output: first component explains 100% of variance
}

// SoftmaxRegression is multinomial logistic regression: it learns linear class
// scores and turns them into probabilities with a softmax. Trained on two clearly
// separated groups, it confidently assigns a new point near the second group to
// class 1 (the everyday "which category does this belong to?" classifier).
func ExampleSoftmaxRegression() {
	x := [][]float64{{0, 0}, {0.2, 0.1}, {5, 5}, {5.1, 4.9}}
	y := []int{0, 0, 1, 1}
	var m classic.SoftmaxRegression
	if err := m.Fit(x, y, 2, 3000); err != nil {
		panic(err)
	}
	probs, _ := m.PredictProba([][]float64{{5, 5}})
	fmt.Println(probs[0][1] > probs[0][0]) // class 1 is more likely
	// Output: true
}

// Read two consecutive class probabilities for each observation.
func ExampleSoftmaxRegression_PredictProbaInto() {
	var m classic.SoftmaxRegression
	if err := m.Fit([][]float64{{0}, {1}, {8}, {9}}, []int{0, 0, 1, 1}, 2, 100); err != nil {
		panic(err)
	}
	dst := make([]float64, 4)
	if err := m.PredictProbaInto(dst, [][]float64{{0.5}, {8.5}}); err != nil {
		panic(err)
	}
	fmt.Println(dst[0] > dst[1], dst[3] > dst[2])
	// Output: true true
}

// Reuse the same row-major destination for scores and probabilities.
func ExampleGaussianNB_PredictProbaInto() {
	m := classic.NewGaussianNB()
	if err := m.Fit([][]float64{{0}, {1}, {8}, {9}}, []int{2, 2, 7, 7}); err != nil {
		panic(err)
	}
	q := [][]float64{{0.5}, {8.5}}
	labels := make([]int, len(q))
	scores := make([]float64, len(q)*len(m.Classes()))
	if err := m.PredictInto(labels, q); err != nil {
		panic(err)
	}
	if err := m.JointLogLikelihoodInto(scores, q); err != nil {
		panic(err)
	}
	fmt.Println(labels, scores[0] > scores[1])
	// Each row has columns for classes 2 and 7, in that order.
	if err := m.PredictProbaInto(scores, q); err != nil {
		panic(err)
	}
	fmt.Printf("%.2f %.2f\n", scores[0], scores[3])
	// Output:
	// [2 7] true
	// 1.00 1.00
}

// Request support panels during fitting for a stream of short queries.
func ExampleWithSVMPackedSupports() {
	model := classic.NewSVC(classic.WithSVMPackedSupports(true))
	x := make([][]float64, 64)
	y := make([]float64, len(x))
	for i := range x {
		x[i] = make([]float64, 8)
		x[i][0] = float64(i) / 64
		y[i] = float64(i % 2)
	}
	if err := model.Fit(x, y); err != nil {
		panic(err)
	}
	score, err := model.DecisionFunction(x[:1])
	if err != nil {
		panic(err)
	}
	fmt.Println(len(score))
	// Output: 1
}

// The rows represent (0,0), (1,0), (0,1) and (1,1).
func ExampleCSR() {
	x := classic.CSR{
		Cols:   2,
		RowPtr: []int{0, 0, 1, 2, 4},
		ColInd: []int{0, 1, 0, 1},
		Values: []float64{1, 1, 1, 1},
	}
	var model classic.LinearRegression
	if err := model.FitCSR(x, []float64{1, 3, 4, 6}); err != nil {
		panic(err)
	}
	pred, err := model.PredictCSR(classic.CSR{Cols: 2, RowPtr: []int{0, 0, 1}, ColInd: []int{1}, Values: []float64{2}})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.1f %.1f\n", pred[0], pred[1])
	// Output: 1.0 7.0
}

// An empty query uses the learned intercepts.
func ExampleSoftmaxRegression_FitCSR() {
	x := classic.CSR{Cols: 1, RowPtr: []int{0, 1, 2, 3, 4}, ColInd: []int{0, 0, 0, 0}, Values: []float64{-2, -1, 1, 2}}
	var m classic.SoftmaxRegression
	if err := m.FitCSR(x, []int{0, 1, 0, 1}, 2, 20); err != nil {
		panic(err)
	}
	pr, err := m.PredictProbaCSR(classic.CSR{Cols: 1, RowPtr: []int{0, 0}})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.2f %.2f\n", pr[0][0], pr[0][1])
	// Output: 0.50 0.50
}

// An empty row is an observation at the origin.
func ExampleKMeansCSR() {
	x := classic.CSR{
		Cols: 2, RowPtr: []int{0, 0, 1, 2, 3}, ColInd: []int{0, 1, 1}, Values: []float64{1, 8, 10},
	}
	centers, labels, err := classic.KMeansCSR(x, [][]float64{{0, 0}, {0, 10}}, 20)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels, centers)
	// Output: [0 0 1 1] [[0.5 0] [0 9]]
}

// Empty rows are points at the origin.
func ExampleDBSCAN_FitCSR() {
	x := classic.CSR{
		Cols: 2, RowPtr: []int{0, 0, 1, 2, 3, 4}, ColInd: []int{0, 1, 1, 0}, Values: []float64{.1, 8, 8.1, 12},
	}
	m := classic.NewDBSCAN(classic.WithDBSCANEps(.25), classic.WithDBSCANMinSamples(2))
	labels, err := m.FitCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels, m.CoreSampleIndices())
	// Output: [0 0 1 1 -1] [0 1 2 3]
}

func ExampleKNNClassifier_FitCSR() {
	x := classic.CSR{Cols: 2, RowPtr: []int{0, 1, 2, 3}, ColInd: []int{0, 1, 1}, Values: []float64{1, 1, 2}}
	q := classic.CSR{Cols: 2, RowPtr: []int{0, 1}, ColInd: []int{1}, Values: []float64{1.5}}
	m := classic.NewKNNClassifier(classic.WithKNNK(2))
	if err := m.FitCSR(x, []int{-1, 4, 4}); err != nil {
		panic(err)
	}
	labels, err := m.PredictCSR(q)
	if err != nil {
		panic(err)
	}
	probs, err := m.PredictProbaCSR(q)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels, probs)
	// Output: [4] [[0 1]]
}

func ExampleKNNRegressor_FitCSR() {
	x := classic.CSR{Cols: 2, RowPtr: []int{0, 1, 2, 3}, ColInd: []int{0, 1, 1}, Values: []float64{1, 1, 2}}
	q := classic.CSR{Cols: 2, RowPtr: []int{0, 1}, ColInd: []int{1}, Values: []float64{1.5}}
	m := classic.NewKNNRegressor(classic.WithKNNK(2))
	if err := m.FitCSR(x, []float64{3, 5, 7}); err != nil {
		panic(err)
	}
	values, err := m.PredictCSR(q)
	if err != nil {
		panic(err)
	}
	fmt.Println(values)
	// Output: [6]
}

func ExampleSVC_FitCSR() {
	x := classic.CSR{Cols: 2, RowPtr: []int{0, 1, 2, 3, 4}, ColInd: []int{0, 0, 1, 1}, Values: []float64{1, 2, 1, 2}}
	m := classic.NewSVC(classic.WithSVMKernel(classic.SVMKernelLinear))
	if err := m.FitCSR(x, []float64{-1, -1, 1, 1}); err != nil {
		panic(err)
	}
	scores, err := m.DecisionFunctionCSR(x)
	if err != nil {
		panic(err)
	}
	labels, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(scores[0] < 0, labels)
	// Output: true [-1 -1 1 1]
}

func ExampleGaussianNB_FitCSR() {
	x := classic.CSR{Cols: 2, RowPtr: []int{0, 1, 2, 3, 4}, ColInd: []int{0, 0, 1, 1}, Values: []float64{1, 2, 1, 2}}
	m := classic.NewGaussianNB()
	if err := m.FitCSR(x, []int{0, 0, 1, 1}); err != nil {
		panic(err)
	}
	labels, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	scores, err := m.JointLogLikelihoodCSR(x)
	if err != nil {
		panic(err)
	}
	probs, err := m.PredictProbaCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels, scores[0][0] > scores[0][1], probs[0])
	// Output: [0 0 1 1] true [1 0]
}

func ExamplePCA_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2}, ColInd: []int{1, 1}, Values: []float64{-2, 2}}
	var p classic.PCA
	if err := p.FitCSR(x, 1); err != nil {
		panic(err)
	}
	fmt.Println(p.Mean, p.ExplainedVariance)
	// Output: [0 0 0] [4]
}

func ExampleDecisionTreeClassifier_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{1, 1, 2}, Values: []float64{-2, -1, 3}}
	tree := classic.NewDecisionTreeClassifier()
	if err := tree.FitCSR(x, []int{4, 7, 4, 7}); err != nil {
		panic(err)
	}
	labels, err := tree.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels)
	// Output: [4 7 4 7]
}

func ExampleRandomForestClassifier_FitCSR() {
	x := classic.CSR{Cols: 1, RowPtr: []int{0, 0, 0, 0, 1, 2, 3}, ColInd: []int{0, 0, 0}, Values: []float64{2, 3, 4}}
	m := classic.NewRandomForestClassifier(classic.WithNumTrees(31), classic.WithSeed(17))
	if err := m.FitCSR(x, []int{-1, -1, -1, 1, 1, 1}); err != nil {
		panic(err)
	}
	labels, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels)
	// Output: [-1 -1 -1 1 1 1]
}

func ExampleDecisionTreeRegressor_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{1, 1, 2}, Values: []float64{-2, -1, 3}}
	tree := classic.NewDecisionTreeRegressor(classic.WithMaxDepth(1))
	if err := tree.FitCSR(x, []float64{1, 8, 2, 9}); err != nil {
		panic(err)
	}
	values, err := tree.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(values)
	// Output: [1.5 8.5 1.5 8.5]
}

func ExampleRandomForestRegressor_FitCSR() {
	x := classic.CSR{Cols: 2, RowPtr: []int{0, 0, 0, 0, 1, 2, 3}, ColInd: []int{0, 0, 0}, Values: []float64{2, 3, 4}}
	m := classic.NewRandomForestRegressor(classic.WithNumTrees(31), classic.WithSeed(17), classic.WithMaxFeatures(2))
	if err := m.FitCSR(x, []float64{1, 1, 1, 5, 5, 5}); err != nil {
		panic(err)
	}
	values, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(values[0] < values[5])
	// Output: true
}

func ExampleGradientBoostingRegressor_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{1, 1, 2}, Values: []float64{-2, -1, 3}}
	m := classic.NewGradientBoostingRegressor(classic.WithGBMNEstimators(1), classic.WithGBMMaxDepth(1), classic.WithGBMLearningRate(1))
	if err := m.FitCSR(x, []float64{1, 8, 2, 9}); err != nil {
		panic(err)
	}
	values, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(values)
	// Output: [1.5 8.5 1.5 8.5]
}

func ExampleGradientBoostingClassifier_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2, 3}, ColInd: []int{1, 1, 2}, Values: []float64{-2, -1, 3}}
	m := classic.NewGradientBoostingClassifier(classic.WithGBMHistogram(4), classic.WithGBMNEstimators(8), classic.WithGBMNewtonLeaves())
	if err := m.FitCSR(x, []int{0, 1, 0, 1}); err != nil {
		panic(err)
	}
	probs, err := m.PredictProbaCSR(x)
	if err != nil {
		panic(err)
	}
	labels, err := m.PredictCSR(x)
	if err != nil {
		panic(err)
	}
	fmt.Println(labels, probs[0] < probs[1])
	// Output: [0 1 0 1] true
}

func ExampleGaussianMixture_FitCSR() {
	x := classic.CSR{Cols: 3, RowPtr: []int{0, 1, 1, 2}, ColInd: []int{0, 2}, Values: []float64{3, 6}}
	m := classic.NewGaussianMixture()
	if err := m.FitCSR(x); err != nil {
		panic(err)
	}
	labels := make([]int, 3)
	if err := m.EvaluateCSRInto(nil, nil, labels, x); err != nil {
		panic(err)
	}
	fmt.Println(m.Means[0], labels)
	// Output: [1 0 2] [0 0 0]
}

// Average the class frequencies in reached leaves. The same voting
// option works with FitCSR and PredictCSR.
func ExampleWithForestSoftVoting() {
	model := classic.NewRandomForestClassifier(classic.WithForestSoftVoting(), classic.WithNumTrees(25), classic.WithSeed(17))
	x := [][]float64{{0}, {0}, {0}, {1}, {1}, {1}}
	if err := model.Fit(x, []int{-1, -1, -1, 7, 7, 7}); err != nil {
		panic(err)
	}
	labels, err := model.Predict([][]float64{{0}, {1}})
	if err != nil {
		panic(err)
	}
	fmt.Println(labels)
	// Output: [-1 7]
}

func ExampleSVC_EvaluateInto() {
	m := classic.NewSVC(classic.WithSVMKernel(classic.SVMKernelLinear))
	if err := m.Fit([][]float64{{-2}, {-1}, {1}, {2}}, []float64{0, 0, 1, 1}); err != nil {
		panic(err)
	}
	q := [][]float64{{-3}, {3}}
	scores, labels := make([]float64, len(q)), make([]float64, len(q))
	if err := m.EvaluateInto(scores, labels, q); err != nil {
		panic(err)
	}
	fmt.Println(scores[0] < 0, scores[1] > 0, labels)
	// Output: true true [0 1]
}
