package rl

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestTabularHotBlock(t *testing.T) {
	for n := 1; n <= 161; n++ {
		buf := make([]float64, n+2)
		buf[0], buf[n+1] = 1, 1
		row := buf[1 : n+1]
		index := oneHotStateIndex(n)
		for i := range row {
			row[i] = 1
			if got, err := index(row); got != i || err != nil {
				t.Fatalf("n=%d i=%d got %d err %v", n, i, got, err)
			}
			if n > 1 {
				j := (i + n/2) % n
				for _, x := range []float64{math.Copysign(0, -1), math.SmallestNonzeroFloat64, 1e-9, -1e-9, math.NaN()} {
					row[j] = x
					if got, err := index(row); got != i || err != nil {
						t.Fatalf("n=%d i=%d j=%d value=%g got %d err %v", n, i, j, x, got, err)
					}
				}
				row[j] = 1
				if _, err := index(row); err == nil || !strings.Contains(err.Error(), "multiple 1s") {
					t.Fatalf("n=%d i=%d missed duplicate at %d", n, i, j)
				}
				row[j] = 0
			}
			row[i] = 1 - 5e-10
			if got, err := index(row); got != i || err != nil {
				t.Fatalf("near one n=%d i=%d got %d err %v", n, i, got, err)
			}
			row[i] = 0
		}
		if _, err := index(row); err == nil {
			t.Fatalf("accepted all zeros n=%d", n)
		}
		row[n-1] = math.Inf(1)
		if _, err := index(row); err == nil {
			t.Fatalf("accepted infinity n=%d", n)
		}
	}
}

func TestTabularWideTies(t *testing.T) {
	rng := rand.New(rand.NewPCG(25, 7))
	for _, k := range []int{1, 2, 4, 8, 15, 16, 17, 31, 64, 127, 128, 129, 255, 256, 257, 1024} {
		a := tabularAgent{Q: make([][]float64, 513), numStates: 513, numActions: k}
		for i := range a.Q {
			row := make([]float64, k)
			for j := range row {
				row[j] = float64(rng.IntN(13) - 8)
			}
			switch i % 7 {
			case 0:
				row[0] = math.NaN()
			case 1:
				row[k-1] = math.NaN()
			case 2:
				row[k/2], row[k-1] = math.Inf(1), math.Inf(1)
			case 3:
				for j := range row {
					row[j] = math.Inf(-1)
				}
			case 4:
				clear(row)
				row[0] = math.Copysign(0, -1)
			case 5:
				row[k/2] = math.NaN()
			}
			a.Q[i] = row
		}
		policy := a.Policy()
		for i := range a.Q {
			want := a.greedyAction(i)
			if got := a.GreedyAction(i); got != want || policy[i] != want {
				t.Fatalf("k=%d i=%d got %d policy %d want %d", k, i, got, policy[i], want)
			}
		}
	}
}

type tdWalk struct {
	k, s    int
	actions []int
}

func (e *tdWalk) NumActions() int { return e.k }
func (e *tdWalk) ObsDim() int     { return 2 }
func (e *tdWalk) obs() []float64 {
	if e.s == 0 {
		return []float64{1, 0}
	}
	return []float64{0, 1}
}
func (e *tdWalk) Reset() []float64 { e.s = 0; e.actions = e.actions[:0]; return e.obs() }
func (e *tdWalk) Step(a int) ([]float64, float64, bool) {
	e.actions = append(e.actions, a)
	if len(e.actions)%3 != 0 {
		e.s = 1 - e.s
	}
	return e.obs(), float64((a+len(e.actions))%9 - 4), len(e.actions) == 97
}

// Use an independent action loop with no cached winner. Include self
// transitions and live rows sharing only part of their backing arrays.
func TestTabularBootstrapOrder(t *testing.T) {
	scalar := func(row []float64) int {
		best := 0
		for i, v := range row {
			if v > row[best] {
				best = i
			}
		}
		return best
	}
	for _, k := range []int{2, 4, 8, 11, 16, 63, 128, 192, 257, 1024} {
		for _, offset := range []int{0, 1, k - 1, k} {
			env, ref := &tdWalk{k: k}, &tdWalk{k: k}
			makeAgent := func() *QLearning {
				a := NewQLearning(env, .5, .75, .4, 51, WithEpsilonDecay(.93, .01))
				data := make([]float64, k+offset)
				for i := range data {
					data[i] = float64(i % 5)
				}
				a.Q[0], a.Q[1] = data[:k:k], data[offset:]
				return a
			}
			got, want := makeAgent(), makeAgent()
			for ep := range 16 {
				reward, err := got.Episode(env)
				if err != nil {
					t.Fatal(err)
				}
				ref.Reset()
				var total float64
				for {
					s := ref.s
					action := scalar(want.Q[s])
					if want.rng.Float64() < want.Epsilon {
						action = want.rng.IntN(k)
					}
					_, r, done := ref.Step(action)
					total += r
					target := r
					if !done {
						target += want.Gamma * want.Q[ref.s][scalar(want.Q[ref.s])]
					}
					want.Q[s][action] += want.Alpha * (target - want.Q[s][action])
					if done {
						break
					}
				}
				want.decayEpsilon()
				if total != reward || got.Epsilon != want.Epsilon || !slices.Equal(env.actions, ref.actions) || !slices.EqualFunc(got.Q, want.Q, slices.Equal[[]float64]) {
					t.Fatalf("k=%d offset=%d episode=%d", k, offset, ep)
				}
			}
		}
	}
}

func TestTabularTableRowCapacity(t *testing.T) {
	e := &tdWalk{k: 4}
	q := NewSARSA(e, .5, .5, .1, 9).QTable()
	q[1][0] = 42
	extended := append(q[0], 99)
	if extended[4] != 99 || q[1][0] != 42 || cap(q[0]) != 4 {
		t.Fatal("append crossed a state boundary")
	}
}

func TestTabularPolicyPanels(t *testing.T) {
	for _, width := range []int{8, 16, 24, 32, 64, 120, 128, 136, 256, 512, 1024, 1032} {
		n := width + 3
		a := tabularAgent{Q: make([][]float64, n), numStates: n, numActions: width}
		data := make([]float64, n*(width+1))
		for i := range a.Q {
			start := i*(width+1) + 1
			q := data[start : start+width]
			a.Q[i] = q
			if i < width {
				q[i] = 1
				q[width-1] = 1
			} else {
				q[0] = math.Copysign(0, -1)
			}
		}
		check := func() {
			t.Helper()
			got := a.Policy()
			for i, v := range got {
				if want := a.greedyAction(i); v != want || a.GreedyAction(i) != want {
					t.Fatalf("width=%d row=%d got %d want %d", width, i, v, want)
				}
			}
		}
		check()
		a.Q[width/2][1] = math.NaN()
		a.Q[width/2+1][width-1] = math.Inf(1)
		check()
	}
}

func TestTabularPolicyInto(t *testing.T) {
	for _, k := range []int{2, 3, 4, 8, 24, 64, 128, 192, 256, 320, 1024, 1032, 1088, 4096, 65536, 65537} {
		e := &tdWalk{k: k}
		a := NewQLearning(e, .5, .75, .1, 11)
		b := NewSARSA(e, .5, .75, .1, 11)
		b.Q = a.Q
		out := []int{-1, -1, -1, -1}
		for _, at := range []int{0, k / 2, k - 1} {
			clear(a.Q[0])
			clear(a.Q[1])
			a.Q[0][at], a.Q[0][k-1] = 1, 1
			a.Q[1][k-1] = 1
			if k > 128 {
				a.Q[1][64] = math.NaN()
			}
			for _, run := range []func([]int){a.PolicyInto, b.PolicyInto} {
				out[1], out[2] = -1, -1
				run(out[1:3])
				if !slices.Equal(out, []int{-1, at, k - 1, -1}) || a.GreedyAction(0) != at {
					t.Fatalf("k=%d at=%d got %v", k, at, out)
				}
			}
		}
		for _, n := range []int{1, 3} {
			func() {
				dst := []int{-1, -1, -1}
				defer func() {
					if recover() == nil || !slices.Equal(dst, []int{-1, -1, -1}) {
						t.Fatal("invalid destination accepted or changed")
					}
				}()
				a.PolicyInto(dst[:n])
			}()
		}
	}
}
