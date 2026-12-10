package nlp

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSelectRouterExpertsStridedRows(t *testing.T) {
	// After the maximum swaps into first place, the original second
	// expert precedes the displaced first expert at the tied cutoff.
	storage := tensor.FromFloat64(tensor.Shape{4, 2}, []float64{
		1, math.NaN(), 1, 0, 3, 5, -2, 4,
	})
	scores, err := storage.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	scratch := make([]scoredExpert, 4)
	for row, want := range [][]int{{2, 1}, {0, 2, 3, 1}} {
		k := 2
		if row == 1 {
			k = 8
		}
		got := selectRouterExperts(scores, row, scratch, k)
		if len(got) != len(want) {
			t.Fatalf("row %d returned %d experts, want %d", row, len(got), len(want))
		}
		for i, id := range want {
			if got[i].id != id || math.Float64bits(got[i].score) != math.Float64bits(scores.AtF64(row, id)) {
				t.Fatalf("row %d rank %d returned %+v, want expert %d with its original score", row, i, got[i], id)
			}
		}
	}
}

func TestRouterRankingLargeExpertBank(t *testing.T) {
	const experts = 300
	scores := tensor.New(tensor.F32, tensor.Shape{1, experts})
	values := scores.Storage().F32()
	for i := range values {
		values[i] = float32(i)
	}
	got := selectRouterExperts(scores, 0, routerRanking(experts), 6)
	if len(got) != 6 {
		t.Fatalf("returned %d experts, want 6", len(got))
	}
	for i, expert := range got {
		want := experts - 1 - i
		if expert.id != want || expert.score != float64(want) {
			t.Fatalf("rank %d returned %+v, want expert %d", i, expert, want)
		}
	}
}
