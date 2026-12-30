package rl_test

import (
	"errors"
	"reflect"
	"testing"

	"github.com/jxsl13/goai/rl"
)

func BenchmarkTabularChain(b *testing.B) {
	for _, name := range []string{"Q", "SARSA"} {
		b.Run(name, func(b *testing.B) {
			env := rl.NewChain(512, 128)
			run := rl.NewQLearning(env, .5, .9, .2, 1).Episode
			if name == "SARSA" {
				run = rl.NewSARSA(env, .5, .9, .2, 1).Episode
			}
			for b.Loop() {
				if _, err := run(env); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

type observedChain struct{ *rl.Chain }

func TestChainIndexedEpisodes(t *testing.T) {
	for _, name := range []string{"Q", "SARSA"} {
		makeAgent := func(env rl.Env) interface {
			Episode(rl.Env) (float64, error)
			QTable() [][]float64
		} {
			if name == "Q" {
				return rl.NewQLearning(env, .4, .9, .4, 42, rl.WithEpsilonDecay(.98, .05))
			}
			return rl.NewSARSA(env, .4, .9, .4, 42, rl.WithEpsilonDecay(.98, .05))
		}
		fast, ref := rl.NewChain(11, 30), observedChain{rl.NewChain(11, 30)}
		a, b := makeAgent(fast), makeAgent(ref)
		for i := range 100 {
			r, e := a.Episode(fast)
			want, werr := b.Episode(ref)
			if e != nil || werr != nil || r != want || !reflect.DeepEqual(a.QTable(), b.QTable()) {
				t.Fatalf("%s episode %d differs", name, i)
			}
		}
	}
	env := rl.NewChain(11, 30)
	stop := errors.New("custom index called")
	q := rl.NewQLearning(env, .4, .9, .4, 42, rl.WithStateIndexFunc(func([]float64) (int, error) { return 0, stop }))
	if _, err := q.Episode(env); err != stop {
		t.Fatal("custom state mapping bypassed")
	}
}
