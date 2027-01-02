package rl

import (
	"errors"
	"slices"
	"testing"
)

// Wrapping the adapter forces the ordinary one-hot Episode path.
type observedIndexed struct{ Env }

func TestIndexedEpisodeEquivalence(t *testing.T) {
	for _, k := range []int{1, 2, 3, 4, 8, 11, 16, 63, 128, 257, 1024} {
		for _, sarsa := range []bool{false, true} {
			for _, offset := range []int{0, 1, k} {
				makeRun := func(direct bool) (*tabularAgent, func() (float64, error), *[]int) {
					var actions []int
					state := 0
					e := NewIndexedEnv(2, k, func() int {
						actions = actions[:0]
						state = 0
						return state
					}, func(a int) (int, float64, bool) {
						actions = append(actions, a)
						if len(actions)%3 != 0 {
							state = 1 - state
						}
						if len(actions) == 73 {
							return -1, .25, true
						}
						return state, float64((a+len(actions))%9 - 4), false
					})
					if !direct {
						e = observedIndexed{e}
					}
					agent := newTabularAgent(e, .41, .81, .45, 72, WithEpsilonDecay(.95, .1))
					data := make([]float64, k+offset)
					for i := range data {
						data[i] = float64(i % 7)
					}
					agent.Q[0], agent.Q[1] = data[:k:k], data[offset:]
					if sarsa {
						a := &SARSA{agent}
						return &a.tabularAgent, func() (float64, error) { return a.Episode(e) }, &actions
					}
					a := &QLearning{agent}
					return &a.tabularAgent, func() (float64, error) { return a.Episode(e) }, &actions
				}
				fast, run, actions := makeRun(true)
				ref, check, want := makeRun(false)
				for i := range 10 {
					if i == 3 {
						fast.Epsilon, ref.Epsilon = 0, 0
					}
					if i == 6 {
						fast.Epsilon, ref.Epsilon = .7, .7
					}
					got, err := run()
					reward, other := check()
					if err != nil || other != nil || got != reward || fast.Epsilon != ref.Epsilon || !slices.Equal(*actions, *want) || !slices.EqualFunc(fast.Q, ref.Q, slices.Equal[[]float64]) {
						t.Fatalf("actions=%d SARSA=%t offset=%d episode=%d reward=%v/%v err=%v/%v", k, sarsa, offset, i, got, reward, err, other)
					}
				}
			}
		}
	}
}

func TestIndexedEnvValidation(t *testing.T) {
	start, next, terminal := 0, 1, false
	reset := func() int { return start }
	step := func(int) (int, float64, bool) { return next, 1, terminal }
	e := NewIndexedEnv(2, 3, reset, step)
	first := e.Reset()
	second, _, _ := e.Step(1)
	terminal, next = true, -1
	last, _, _ := e.Step(0)
	if e.NumActions() != 3 || e.ObsDim() != 2 || !slices.Equal(first, []float64{1, 0}) || !slices.Equal(second, []float64{0, 1}) || !slices.Equal(last, []float64{0, 0}) {
		t.Fatal("incorrect one-hot adapter")
	}
	stop := errors.New("stop")
	a := NewSARSA(e, .5, .75, 0, 9, WithStateIndexFunc(func(obs []float64) (int, error) { return 0, stop }))
	if _, err := a.Episode(e); err != stop {
		t.Fatal("custom indexer bypassed")
	}
	q := NewQLearning(e, .5, .75, .7, 1, WithEpsilonDecay(.5, 0))
	for _, tc := range []struct {
		s, n int
		done bool
	}{{-1, 0, true}, {2, 0, true}, {0, -1, false}, {0, -2, true}, {0, 2, true}} {
		start, next, terminal = tc.s, tc.n, tc.done
		if _, err := q.Episode(e); err == nil || q.Epsilon != .7 || !slices.Equal(q.Q[0], []float64{0, 0, 0}) {
			t.Fatal("invalid index accepted or applied")
		}
	}
	for _, bad := range []func(){
		func() { NewIndexedEnv(0, 1, reset, step) }, func() { NewIndexedEnv(1, -1, reset, step) },
		func() { NewIndexedEnv(1, 1, nil, step) }, func() { NewIndexedEnv(1, 1, reset, nil) },
		func() { start = -1; e.Reset() }, func() { next = 2; e.Step(0) },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatal("invalid argument accepted")
				}
			}()
			bad()
		}()
	}
}
