package nlp

import (
	"errors"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestDeepSeekV4SharedKVTable(t *testing.T) {
	for _, tc := range []struct {
		ratio, pos int
		picked     [][]int
		want       [][]uint32
	}{
		{0, 3, nil, [][]uint32{{0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}}},
		{128, 126, nil, [][]uint32{{0, 1, 2, 3}, {1, 2, 3, 4, 6}, {2, 3, 4, 5, 6}}},
		{4, 10, [][]int{nil, {0, 2}, {1, 2}}, [][]uint32{{0, 1, 2, 3, 6, 7}, {1, 2, 3, 4, 6, 8}, {2, 3, 4, 5, 7, 8}}},
	} {
		const stride = 7
		ids := sharedKVTable(3, 3, tc.pos, 4, tc.ratio, stride, tc.picked)
		for row, want := range tc.want {
			entry := ids[row*stride:][:stride]
			if got := entry[1 : 1+entry[0]]; !slices.Equal(got, want) {
				t.Fatalf("ratio %d row %d got %v want %v", tc.ratio, row, got, want)
			}
		}
	}
}

type v4AttentionProbe struct {
	calls int
	err   error
}

func (p *v4AttentionProbe) SharedKV512(out, q, window, blocks, sinks []float32, indices []uint32, stride int) error {
	p.calls++
	return p.err
}

func TestDeepSeekV4SharedKVFallback(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, false)
	const before = 95
	m.Config.Window = 96
	m.Config.IndexBlocks = 2
	st := m.NewDecodeState()
	st.pos = before
	dim := m.Config.HeadDim
	st.layers[1].window = make([]float32, (before+1)*dim)
	st.layers[1].blocks.keys = make([]float32, 24*dim)
	st.layers[1].blocks.keys[4*dim] = 1
	q := make([]float32, m.Config.Heads*dim)
	out := make([]float32, len(q))
	angles := make([]qwen35Angle, m.Config.RopeDim/2)
	probe := &v4AttentionProbe{err: backend.ErrQuantUnsupported}
	m.attention = probe
	calls := 0
	selectKeys := func(row, visible int) []int {
		calls++
		if row != 0 || visible != 24 {
			t.Fatalf("selection %d/%d", row, visible)
		}
		return []int{4, 8}
	}
	if err := m.attendValues(st, 1, before, q, out, angles, selectKeys); err != nil {
		t.Fatal(err)
	}
	if calls != 1 || probe.calls != 1 || out[0] <= 0 {
		t.Fatalf("selections=%d device=%d value=%g", calls, probe.calls, out[0])
	}
	probe.err = errors.New("submission failed")
	if err := m.attendValues(st, 1, before, q, out, angles, selectKeys); !errors.Is(err, probe.err) {
		t.Fatalf("device failure: %v", err)
	}
}

func TestDeepSeekV4SharedKVLimits(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, false)
	m.Config.Window = 128
	dim := m.Config.HeadDim
	q := make([]float32, m.Config.Heads*dim)
	angles := make([]qwen35Angle, m.Config.RopeDim/2)
	for _, tc := range []struct {
		before, blocks     int
		indexed, useDevice bool
	}{
		{94, 24, false, false},
		{95, 24, false, true},
		{127, 896, false, true},
		{127, 897, false, false},
		{127, 4096, true, true},
		{127, 4097, true, false},
	} {
		st := m.NewDecodeState()
		st.pos = tc.blocks*4 - 1
		st.layers[1].window = make([]float32, (tc.before+1)*dim)
		st.layers[1].blocks.keys = make([]float32, tc.blocks*dim)
		probe := new(v4AttentionProbe)
		m.attention = probe
		var selectKeys func(int, int) []int
		if tc.indexed {
			selectKeys = func(row, visible int) []int { return []int{0, visible - 1} }
		}
		if err := m.attendValues(st, 1, tc.before, q, make([]float32, len(q)), angles, selectKeys); err != nil {
			t.Fatal(err)
		}
		if (probe.calls == 1) != tc.useDevice {
			t.Fatalf("limits %+v: %d device calls", tc, probe.calls)
		}
	}
}
