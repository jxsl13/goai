package rl_test

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/rl"
)

// The environment reuses one observation buffer. Every transition uses
// the previous action, so a change in tie order can alter the trajectory.
type tabularCycle struct {
	n, actions, state, steps int
	indexed                  bool
	obs                      []float64
}

func (e *tabularCycle) NumActions() int { return e.actions }
func (e *tabularCycle) ObsDim() int     { return len(e.obs) }
func (e *tabularCycle) set(s int) []float64 {
	if e.indexed {
		e.obs[0] = float64(s)
	} else {
		e.obs[e.state] = 0
		e.obs[s] = 1
	}
	e.state = s
	return e.obs
}
func (e *tabularCycle) Reset() []float64 {
	e.steps = 0
	return e.set(e.n / 3)
}
func (e *tabularCycle) Step(a int) ([]float64, float64, bool) {
	s := (e.state*17 + 3*a + 5) % e.n
	e.steps++
	return e.set(s), float64((s+a)%9-4) / 8, e.steps == 256
}

type tabularCase struct {
	name string
	n, k int
}

var tabularCases = []tabularCase{
	{"tiny", 8, 2}, {"grid", 64, 4}, {"medium", 512, 8}, {"large", 4096, 4}, {"long", 32768, 8},
	{"actions", 512, 64}, {"wide", 1024, 256}, {"bandit", 256, 1024},
}

func (tc tabularCase) env(indexed bool) *tabularCycle {
	width := tc.n
	if indexed {
		width = 1
	}
	return &tabularCycle{n: tc.n, actions: tc.k, indexed: indexed, obs: make([]float64, width)}
}

type tdAgent interface {
	Episode(rl.Env) (float64, error)
	QTable() [][]float64
	Policy() []int
	PolicyInto([]int)
}

func (tc tabularCase) agent(e rl.Env, sarsa bool, epsilon float64) tdAgent {
	var opts []rl.TabularOption
	if e.ObsDim() == 1 {
		opts = []rl.TabularOption{rl.WithNumStates(tc.n), rl.WithStateIndexFunc(func(x []float64) (int, error) { return int(x[0]), nil })}
	}
	if sarsa {
		return rl.NewSARSA(e, .5, .5, epsilon, 23, opts...)
	}
	return rl.NewQLearning(e, .5, .5, epsilon, 23, opts...)
}

func seedTabular(q [][]float64) {
	for i, row := range q {
		for j := range row {
			row[j] = float64(((i+1)*37+(j+3)*79+i*j*17)%211-105) / 128
		}
	}
}

func BenchmarkTabularWorkload(b *testing.B) {
	for _, tc := range tabularCases {
		e := tc.env(false)
		b.Run(tc.name+"/init", func(b *testing.B) {
			for b.Loop() {
				_ = rl.NewQLearning(e, .5, .5, 0, 23)
			}
		})
		b.Run(tc.name+"/policy", func(b *testing.B) {
			a := tc.agent(e, false, 0)
			seedTabular(a.QTable())
			for b.Loop() {
				_ = a.Policy()
			}
		})
		b.Run(tc.name+"/reuse", func(b *testing.B) {
			a := tc.agent(e, false, 0)
			seedTabular(a.QTable())
			dst := make([]int, tc.n)
			for b.Loop() {
				a.PolicyInto(dst)
			}
		})
		for _, sarsa := range []bool{false, true} {
			b.Run(tc.name+"/"+map[bool]string{false: "q-direct", true: "sarsa-direct"}[sarsa], func(b *testing.B) {
				env := tc.direct()
				a := tc.agent(env, sarsa, 0)
				seedTabular(a.QTable())
				for b.Loop() {
					if _, err := a.Episode(env); err != nil {
						b.Fatal(err)
					}
				}
			})
			for _, indexed := range []bool{false, true} {
				name := fmt.Sprintf("%s/%s-%s", tc.name, map[bool]string{false: "q", true: "sarsa"}[sarsa], map[bool]string{false: "onehot", true: "index"}[indexed])
				b.Run(name, func(b *testing.B) {
					e := tc.env(indexed)
					a := tc.agent(e, sarsa, 0)
					seedTabular(a.QTable())
					for b.Loop() {
						if _, err := a.Episode(e); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}

func TestExportTabular(t *testing.T) {
	dir := os.Getenv("GOAI_TD_DIR")
	if dir == "" {
		t.Skip("set GOAI_TD_DIR to export")
	}
	for _, tc := range tabularCases {
		for _, sarsa := range []bool{false, true} {
			for _, eps := range []float64{0, .27} {
				name := fmt.Sprintf("%s-%s-%g.bin", tc.name, map[bool]string{false: "q", true: "sarsa"}[sarsa], eps)
				out, err := os.Create(filepath.Join(dir, name))
				if err != nil {
					t.Fatal(err)
				}
				write := func(v any) {
					if err := binary.Write(out, binary.LittleEndian, v); err != nil {
						t.Fatal(err)
					}
				}
				e := tc.env(false)
				a := tc.agent(e, sarsa, eps)
				indexed := tc.env(true)
				ref := tc.agent(indexed, sarsa, eps)
				direct := tc.direct()
				fast := tc.agent(direct, sarsa, eps)
				seedTabular(fast.QTable())
				seedTabular(a.QTable())
				seedTabular(ref.QTable())
				for _, v := range a.Policy() {
					write(int64(v))
				}
				for range 32 {
					reward, err := a.Episode(e)
					if err != nil {
						t.Fatal(err)
					}
					check, err := ref.Episode(indexed)
					if err != nil || check != reward {
						t.Fatalf("%s indexed reward mismatch: %v", name, err)
					}
					if v, err := fast.Episode(direct); err != nil || v != reward {
						t.Fatalf("%s direct reward mismatch: %v", name, err)
					}
					write(reward)
				}
				if !slices.EqualFunc(a.QTable(), ref.QTable(), slices.Equal[[]float64]) || !slices.Equal(a.Policy(), ref.Policy()) {
					t.Fatalf("%s indexed table or policy mismatch", name)
				}
				if !slices.EqualFunc(a.QTable(), fast.QTable(), slices.Equal[[]float64]) || !slices.Equal(a.Policy(), fast.Policy()) {
					t.Fatalf("%s direct table or policy mismatch", name)
				}
				for _, row := range a.QTable() {
					write(row)
				}
				for _, v := range a.Policy() {
					write(int64(v))
				}
				if err := out.Close(); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
}

func (tc tabularCase) direct() rl.Env {
	var state, steps int
	return rl.NewIndexedEnv(tc.n, tc.k, func() int {
		state, steps = tc.n/3, 0
		return state
	}, func(a int) (int, float64, bool) {
		state = (state*17 + 3*a + 5) % tc.n
		steps++
		return state, float64((state+a)%9-4) / 8, steps == 256
	})
}
