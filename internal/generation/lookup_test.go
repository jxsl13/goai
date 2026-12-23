package generation

import "testing"

func TestLookupIn(t *testing.T) {
	text := []int{1, 2, 3, 4, 9, 2, 3, 4, 5, 3, 4}
	for _, tc := range []struct {
		history      []int
		maximum      int
		from, length int
	}{
		{[]int{7, 9, 2, 3, 4}, 8, 8, 4},     // the longest match wins
		{[]int{7, 9, 2, 3, 4}, 2, 4, 2},     // the first one among equals
		{[]int{8, 5, 3, 4}, 8, 4, 2},        // nothing follows the last tokens
		{[]int{4, 5}, 8, 9, 2},              // shorter than the maximum
		{[]int{1, 2, 3, 4, 9}, 5, 5, 5},     // the whole history
		{[]int{0, 1, 2, 3, 4, 9}, 9, 5, 5},  // reaches the start of the text
		{[]int{8}, 8, 0, 0}, {nil, 8, 0, 0}, // no match
	} {
		if from, length := LookupIn(text, tc.history, tc.maximum); from != tc.from || length != tc.length {
			t.Errorf("%v up to %d: %d tokens before %d, want %d before %d", tc.history, tc.maximum, length, from, tc.length, tc.from)
		}
	}
	if from, length := LookupIn(nil, []int{1}, 8); from != 0 || length != 0 {
		t.Errorf("empty text matched %d tokens before %d", length, from)
	}
}
