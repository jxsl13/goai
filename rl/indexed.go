package rl

import (
	"fmt"

	"github.com/jxsl13/goai/internal/strided"
)

// NewIndexedEnv adapts an environment with integer state IDs to [Env].
// reset returns the starting state. step takes an action and returns the
// next state, reward and terminal flag. States must be in [0, states)
// and actions in [0, actions). A terminal step may return -1 instead of
// a next state. NewIndexedEnv panics for nonpositive dimensions or
// nil callbacks. Invalid state IDs cause a direct tabular episode to
// return an error and cause Reset or Step to panic.
//
// [QLearning] and [SARSA] using the default state mapping consume the
// IDs directly. Other agents, wrappers and custom state indexers see
// fresh one-hot observations (all zeros for a terminal -1).
func NewIndexedEnv(states, actions int, reset func() int, step func(int) (int, float64, bool)) Env {
	if states <= 0 || actions <= 0 || reset == nil || step == nil {
		panic("rl: indexed environment requires positive dimensions and non-nil callbacks")
	}
	return &indexedEnv{states, actions, reset, step}
}

type indexedEnv struct {
	states, actions int
	reset           func() int
	step            func(int) (int, float64, bool)
}

func (e *indexedEnv) NumActions() int  { return e.actions }
func (e *indexedEnv) ObsDim() int      { return e.states }
func (e *indexedEnv) Reset() []float64 { return e.obs(e.reset(), false) }
func (e *indexedEnv) Step(a int) ([]float64, float64, bool) {
	s, r, done := e.step(a)
	return e.obs(s, done), r, done
}

func (e *indexedEnv) obs(s int, done bool) []float64 {
	obs := make([]float64, e.states)
	if !done || s != -1 {
		obs[s] = 1
	}
	return obs
}

func (e *indexedEnv) invalidState(s int) error {
	return fmt.Errorf("rl: state index %d outside [0,%d)", s, e.states)
}

// Both updates select a next action before updating the current
// cell. SARSA always commits to it. Q-learning only reuses it if the
// write cannot affect the next row, and still draws for exploration.
func (a *tabularAgent) indexedEpisode(e *indexedEnv, sarsa bool) (float64, error) {
	s := e.reset()
	if uint(s) >= uint(e.states) {
		return 0, e.invalidState(s)
	}
	action := a.epsilonGreedy(s, -1)
	var total float64
	for {
		next, r, done := e.step(action)
		if uint(next) >= uint(e.states) && !(done && next == -1) {
			return 0, e.invalidState(next)
		}
		total += r
		row := a.Q[s]
		if done {
			row[action] += a.Alpha * (r - row[action])
			a.decayEpsilon()
			return total, nil
		}
		dest := a.Q[next][:a.numActions]
		// Keep one draw per action even at zero exploration. SARSA
		// samples the action before bootstrapping. Q-learning always
		// uses the maximum, even on an exploration step.
		explore := a.rng.Float64() < a.Epsilon
		var choice int
		if sarsa && explore {
			choice = a.rng.IntN(a.numActions)
		} else {
			choice = indexedGreedy(dest)
		}
		target := r + a.Gamma*dest[choice]
		row[action] += a.Alpha * (target - row[action])
		if !sarsa {
			if explore {
				choice = a.rng.IntN(a.numActions)
			} else if strided.Overlap(row[action:action+1], dest) {
				choice = indexedGreedy(dest)
			}
		}
		s, action = next, choice
	}
}

func indexedGreedy(row []float64) int {
	if len(row) >= 16 {
		return greedyWide(row)
	}
	return greedyRow(row)
}
