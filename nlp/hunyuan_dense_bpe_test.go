package nlp

import (
	"slices"
	"testing"
)

func TestHunyuanDenseSplit(t *testing.T) {
	text := "章番号12345 hello!abcé #中文ラ  Türkçe\nfoo🙂bar"
	want := []string{"章番号", "123", "45", " hello", "!abc", "é", " #", "中文ラ", " ", " Türkçe", "\n", "foo", "🙂", "bar"}
	got := slices.Collect(splitHunyuanDense(text, false))
	if !slices.Equal(got, want) {
		t.Fatalf("split = %q, want %q", got, want)
	}
}
