package nlp

import (
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
)

type deltaTestTeam struct {
	backend.Backend
	calls int
}

func (*deltaTestTeam) Name() backend.Name { return backend.CPUQ8K }

func (p *deltaTestTeam) RunDecodeRows(n int, wide bool, run func(int, int)) bool {
	p.calls++
	if n != 5 || wide {
		panic("unexpected DeltaNet partition")
	}
	var wg sync.WaitGroup
	wg.Go(func() { run(2, 5) })
	run(0, 2)
	wg.Wait()
	return true
}

// Compare an uneven split by key head with a full-width convolution
// followed by the value-head broadcast in GGUF order.
func TestQwen35DeltaHeadPartitions(t *testing.T) {
	for _, heads := range []int{1, 5} {
		checkDeltaHeadPartitions(t, heads)
	}
}

func checkDeltaHeadPartitions(t *testing.T, heads int) {
	t.Helper()
	c := Qwen35Config{KeyHeads: heads, ValueHeads: 20, StateDim: 128, ConvKernel: 4, Eps: 1e-6}
	sd, kd, vd, cd := c.StateDim, c.keyDim(), c.valueDim(), c.convDim()
	values := func(n, seed int) []float32 {
		data := make([]float32, n)
		for i := range data {
			data[i] = float32((i*seed+13)%239-119) / 256
		}
		return data
	}
	state := func() *Qwen35DecodeState {
		return &Qwen35DecodeState{conv: [][]float32{values(cd*3, 13)}, ssm: [][]float32{values(vd*sd, 17)}}
	}
	d := QuantQwen35DeltaNet{Conv: values(cd*4, 11), DtBias: values(c.ValueHeads, 19), A: values(c.ValueHeads, 23), Norm: values(sd, 31)}
	for _, rows := range []int{1, 3} {
		input := qwen35PackedPair(values(rows*(cd+vd), 41), cd, vd)
		gates := qwen35PackedPair(values(rows*2*c.ValueHeads, 47), c.ValueHeads, c.ValueHeads)
		want, checkpoint := state(), state()
		mixed := make([]float32, rows*cd)
		qwen35ConvolveRange(input, d.Conv, want.conv[0], mixed, checkpoint.conv[0], cd, 4, 0, cd)
		expected := make([]float32, rows*vd)
		scale := float32(1 / math.Sqrt(float64(sd)))
		for token := range rows {
			row := mixed[token*cd:][:cd]
			for i := 0; i < 2*kd; i += sd {
				l2NormInPlace(row[i:i+sd], c.Eps)
			}
			beta, alpha := gates.row(token)
			_, z := input.row(token)
			for hv := range c.ValueHeads {
				start := hv % c.KeyHeads * sd
				s := want.ssm[0][hv*sd*sd:][:sd*sd]
				out := expected[token*vd+hv*sd:][:sd]
				decay := float32(math.Exp(float64(softplus32(alpha[hv]+d.DtBias[hv]) * d.A[hv])))
				qwen35DeltaHead(s, out, row[start:][:sd], row[kd+start:][:sd], row[2*kd+hv*sd:][:sd], decay, sigmoid32(beta[hv]), scale)
				rmsNormInto(out, out, d.Norm, c.Eps)
				qwen35ApplyGate(out, z[hv*sd:][:sd])
			}
			if token == 0 {
				copy(checkpoint.ssm[0], want.ssm[0])
			}
		}
		team := new(deltaTestTeam)
		ctx := backend.NewContext().WithBackend(team)
		got, saved := state(), state()
		actual := d.updateHeads(ctx, c, got, 0, input, gates, rows, saved)
		wantCalls := 0
		if rows == 1 && heads > 1 {
			wantCalls = 1
		}
		if team.calls != wantCalls {
			t.Fatalf("%d rows: %d native calls", rows, team.calls)
		}
		for _, tc := range []struct {
			name      string
			got, want []float32
		}{
			{"output", actual, expected}, {"window", got.conv[0], want.conv[0]}, {"state", got.ssm[0], want.ssm[0]},
			{"saved window", saved.conv[0], checkpoint.conv[0]}, {"saved state", saved.ssm[0], checkpoint.ssm[0]},
		} {
			if !slices.EqualFunc(tc.got, tc.want, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatalf("%d rows: changed %s", rows, tc.name)
			}
		}
	}
}
