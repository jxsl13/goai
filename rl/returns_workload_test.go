package rl_test

import (
	"testing"

	"github.com/jxsl13/goai/rl"
)

type rolloutCase struct {
	name                string
	steps, envs, period int
}

var rolloutCases = []rolloutCase{
	{"short", 64, 1, 13}, {"single", 4096, 1, 67}, {"long", 65536, 1, 0},
	{"odd", 129, 7, 5}, {"vector", 128, 32, 31}, {"wide", 512, 128, 127}, {"parallel", 1024, 512, 47},
}

func (c rolloutCase) data() ([]float64, []float64, []bool, []float64, []bool) {
	n := c.steps * c.envs
	r, v, d := make([]float64, n), make([]float64, n), make([]bool, n)
	for i := range r {
		r[i] = float64((i*71+13)%1021-510) / 512
		v[i] = float64((i*41+91)%997-498) / 256
		d[i] = c.period > 0 && (i/c.envs+3*(i%c.envs))%c.period == 0
	}
	nv, nd := make([]float64, c.envs), make([]bool, c.envs)
	for j := range nv {
		nv[j] = float64(j+1) / 128
		nd[j] = j%3 == 2
	}
	return r, v, d, nv, nd
}

func BenchmarkRolloutSingle(b *testing.B) {
	for _, c := range rolloutCases {
		if c.envs != 1 {
			continue
		}
		r, v, d, nv, nd := c.data()
		b.Run(c.name+"/discount", func(b *testing.B) {
			for b.Loop() {
				rl.DiscountedReturns(r, .99)
			}
		})
		b.Run(c.name+"/gae", func(b *testing.B) {
			for b.Loop() {
				rl.GAE(r, v, d, nv[0], nd[0], .99, .95)
			}
		})
	}
}

// BenchmarkRolloutColumns measures the existing public functions with
// time-major input and output. Reuse all staging and destination buffers.
func BenchmarkRolloutColumns(b *testing.B) {
	for _, c := range rolloutCases {
		if c.envs == 1 {
			continue
		}
		r, v, d, nv, nd := c.data()
		x, y, z := make([]float64, c.steps), make([]float64, c.steps), make([]bool, c.steps)
		a, tgt := make([]float64, len(r)), make([]float64, len(r))
		b.Run(c.name+"/discount", func(b *testing.B) {
			for b.Loop() {
				for j := range c.envs {
					for i := range x {
						x[i] = r[i*c.envs+j]
					}
					g := rl.DiscountedReturns(x, .99)
					for i, t := range g {
						a[i*c.envs+j] = t
					}
				}
			}
		})
		b.Run(c.name+"/gae", func(b *testing.B) {
			for b.Loop() {
				for j := range c.envs {
					for i := range x {
						k := i*c.envs + j
						x[i], y[i], z[i] = r[k], v[k], d[k]
					}
					adv, targets := rl.GAE(x, y, z, nv[j], nd[j], .99, .95)
					for i, t := range adv {
						k := i*c.envs + j
						a[k], tgt[k] = t, targets[i]
					}
				}
			}
		})
	}
}
