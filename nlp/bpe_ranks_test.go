package nlp

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestMergeRanksBoundaries(t *testing.T) {
	// Same bytes with different splits, padding bytes, and both sides of
	// the compact-key boundary must remain distinguishable.
	rules := []string{"a bc", "ab c", "ab c\x00", "é 界", "a  b", "12345678901234 5", "12345678901234 56", "a b"}
	src := append(slices.Clone(rules), "a bc", "12345678901234 56", "invalid")
	tok, err := NewBPE([]string{"a", "b"}, src)
	if err != nil {
		t.Fatal(err)
	}
	for i, rule := range rules {
		left, right, _ := strings.Cut(rule, " ")
		if got := tok.merges.rank(left+right, len(left)); got != i {
			t.Fatalf("rank of %q = %d, want %d", rule, got, i)
		}
	}
	if got := tok.merges.rank("abc\x00", 1); got != math.MaxInt {
		t.Fatalf("unexpected rank %d for absent split", got)
	}
	data, err := tok.ToJSON()
	if err != nil {
		t.Fatal(err)
	}
	restored, err := BPEFromJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	if got := restored.merges.ordered(); !slices.Equal(got, rules) {
		t.Fatalf("round trip got %q, want %q", got, rules)
	}
}

func TestMergeRanksControlTokens(t *testing.T) {
	vocab := []string{"abc", "1234567890123456", "xyz"}
	tok, err := NewBPE(vocab, []string{"a bc", "ab c", "1 234567890123456", "123456789012345 6", "x yz"})
	if err != nil {
		t.Fatal(err)
	}
	tok.pre = &bpeQwen4
	tok.AddSpecialTokens(map[string]int{vocab[0]: 0, vocab[1]: 1})
	if got := tok.merges.ordered(); !slices.Equal(got, []string{"x yz"}) {
		t.Fatalf("remaining rules %q", got)
	}
}
