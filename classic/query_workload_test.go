package classic

import (
	"crypto/sha256"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type queryCase struct {
	name            string
	n, d, q, unique int
}

var queryCases = []queryCase{
	{"one", 512, 16, 1024, 1},
	{"few", 512, 16, 1024, 16},
	{"mixed", 512, 16, 1024, 128},
	{"wide", 512, 64, 1025, 33},
	{"constant", 512, 16, 1024, 32},
	{"sparse", 512, 64, 1024, 32},
	{"shuffled", 512, 16, 1024, 32},
	{"shuffledSparse", 512, 64, 1024, 32},
	{"varying", 512, 16, 1024, 1024},
	{"distinct", 512, 16, 1024, 1024},
	{"short", 512, 16, 32, 32},
}

func (c queryCase) data() ([][]float64, []int, []float64, [][]float64) {
	rows, _ := knnGeometryData(c.n+c.q, c.d, "uniform")
	x, q := rows[:c.n], rows[c.n:]
	for i := range q {
		if c.name == "sparse" || c.name == "shuffledSparse" {
			clear(q[i])
			q[i][1+i%c.unique] = 1
		} else {
			copy(q[i], q[i%c.unique])
			if c.name == "constant" || c.name == "varying" {
				q[i][0], q[i][c.d/2], q[i][c.d-1] = .5, .5, .5
			}
		}
	}
	if c.name == "shuffled" || c.name == "shuffledSparse" {
		rng := rand.New(rand.NewPCG(45, 111))
		rng.Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
	}
	y, z := make([]int, c.n), make([]float64, c.n)
	for i, r := range x {
		z[i] = r[0] - .75*r[1] + r[2]*r[3] - .4
		if z[i] > 0 {
			y[i] = 1
		}
	}
	return x, y, z, q
}

func (c queryCase) predictors(t testing.TB, export bool) map[string]func() ([]float64, error) {
	x, y, z, q := c.data()
	labels := make([]float64, len(y))
	for i, v := range y {
		labels[i] = float64(v)
	}
	a, b := NewKNNClassifier(), NewKNNRegressor(WithKNNWeights(KNNDistance))
	svc := NewSVC(WithSVMKernel(SVMKernelRBF), WithSVMGamma(1/float64(c.d)))
	f, g := NewRandomForestClassifier(WithNumTrees(48), WithForestMaxDepth(8), WithSeed(17)), NewRandomForestRegressor(WithNumTrees(48), WithForestMaxDepth(8), WithSeed(17))
	boost := NewGradientBoostingRegressor(WithGBMNEstimators(48))
	nb := NewGaussianNB()
	classes := make([]int, c.n)
	for i, r := range x {
		classes[i] = int(r[0] * 8)
	}
	mix := NewGaussianMixture(WithGMMComponents(4), WithGMMMaxIter(5), WithGMMSeed(17))
	for _, err := range []error{a.Fit(x, y), b.Fit(x, z), svc.Fit(x, labels), f.Fit(x, y), g.Fit(x, z), mix.Fit(x), boost.Fit(x, z), nb.Fit(x, classes)} {
		if err != nil {
			t.Fatal(err)
		}
	}
	asFloat := func(a []int, err error) ([]float64, error) {
		if !export {
			return nil, err
		}
		dst := make([]float64, len(a))
		for i, v := range a {
			dst[i] = float64(v)
		}
		return dst, err
	}
	return map[string]func() ([]float64, error){
		"knn":       func() ([]float64, error) { return asFloat(a.Predict(q)) },
		"knnReg":    func() ([]float64, error) { return b.Predict(q) },
		"svc":       func() ([]float64, error) { return svc.DecisionFunction(q) },
		"forest":    func() ([]float64, error) { return asFloat(f.Predict(q)) },
		"forestReg": func() ([]float64, error) { return g.Predict(q) },
		"boost":     func() ([]float64, error) { return boost.Predict(q) },
		"nb":        func() ([]float64, error) { return asFloat(nb.Predict(q)) },
		"gmm":       func() ([]float64, error) { return mix.ScoreSamples(q) },
	}
}

var queryOps = []string{"knn", "knnReg", "svc", "forest", "forestReg", "gmm", "boost", "nb"}

func BenchmarkQueryReuse(b *testing.B) {
	for _, c := range queryCases {
		predictors := c.predictors(b, false)
		for _, op := range queryOps {
			predict := predictors[op]
			b.Run(c.name+"/"+op, func(b *testing.B) {
				for b.Loop() {
					if _, err := predict(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportQueryReuse(t *testing.T) {
	dir := os.Getenv("GOAI_QUERY_DIR")
	if dir == "" {
		t.Skip("set GOAI_QUERY_DIR for comparisons")
	}
	for _, c := range queryCases {
		x, y, z, q := c.data()
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(c.n), int64(c.d), int64(c.q), int64(c.unique)})
		for _, r := range x {
			write(r)
		}
		for _, v := range y {
			write(int64(v))
		}
		write(z)
		for _, r := range q {
			write(r)
		}
		predictors := c.predictors(t, true)
		for _, op := range queryOps {
			v, err := predictors[op]()
			if err != nil {
				t.Fatal(err)
			}
			write(v)
			h := sha256.New()
			if err := binary.Write(h, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s/%s %x", c.name, op, h.Sum(nil))
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkQueryDetection(b *testing.B) {
	for _, c := range queryCases {
		if c.q < 128 {
			continue
		}
		_, _, _, q := c.data()
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				repeatedQueries(q)
			}
		})
	}
}
