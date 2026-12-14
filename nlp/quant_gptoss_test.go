package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestGPTOSSAttentionSinkAndWindow(t *testing.T) {
	m := quantGPTOSS{context: 4, heads: 2, kvHeads: 1, headDim: 2}
	layer := gptOSSLayer{window: 2, sinks: []float32{0, float32(math.Log(2))}}
	state := gptOSSCache{}
	q := []float32{0, 0, 0, 0}
	k := []float32{0, 0}
	for pos, v := range [][]float32{{6, 12}, {9, 15}, {12, 21}} {
		got := m.attention(&state, &layer, pos, q, k, v)
		want := [][]float32{{3, 6, 2, 4}, {5, 9, 3.75, 6.75}, {7, 12, 5.25, 9}}[pos]
		for i, w := range want {
			if math.Abs(float64(got[i]-w)) > 1e-5 {
				t.Fatalf("pos %d feature %d: got %g, want %g", pos, i, got[i], w)
			}
		}
	}
}

func TestGPTOSSWindowPattern(t *testing.T) {
	const key = "gpt-oss.attention.sliding_window_pattern"
	for _, tc := range []struct {
		setting any
		want    []int
	}{
		{nil, []int{128, 0, 128, 0}},
		{uint32(0), []int{128, 128, 128, 128}},
		{uint32(3), []int{128, 128, 0, 128}},
		{[]any{false, true, true, false}, []int{0, 128, 128, 0}},
	} {
		meta := map[string]any{}
		if tc.setting != nil {
			meta[key] = tc.setting
		}
		got, err := gptOSSWindows(meta, 4, 128)
		if err != nil || !slices.Equal(got, tc.want) {
			t.Fatalf("setting %v: got %v, %v; want %v", tc.setting, got, err, tc.want)
		}
	}
	if _, err := gptOSSWindows(map[string]any{key: []any{true}}, 4, 128); err == nil {
		t.Fatal("accepted a truncated sliding-window pattern")
	}
}
