package backend_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
)

func ExampleExpertToken() {
	// Token 3 routes to two experts. Each expert receives its own row weight.
	first := backend.ExpertToken{Row: 3, Weight: 0.75}
	second := backend.ExpertToken{Row: 3, Weight: 0.25}
	fmt.Println(first.Row, first.Weight+second.Weight)
	// Output: 3 1
}

func ExampleQ4KExpert() {
	// A 256-by-256 Q4_K projection stores 256 blocks of 144 bytes.
	zeros := make([]byte, 256*144)
	expert := backend.Q4KExpert{
		Gate: zeros, Up: zeros, Down: zeros,
		Tokens: []backend.ExpertToken{{Row: 0, Weight: 1}, {Row: 2, Weight: 0.5}},
	}
	for _, token := range expert.Tokens {
		fmt.Println(token.Row, token.Weight)
	}
	// Output:
	// 0 1
	// 2 0.5
}

func ExampleRoutedQ4KSwiGLU() {
	_, grouped := backend.Reference().(backend.RoutedQ4KSwiGLU)
	if !grouped {
		fmt.Println("use per-expert projections")
	}
	// Output: use per-expert projections
}

func ExampleRoutedIQExperts() {
	// An optional expert bank is absent when the checkpoint cannot be mapped.
	var bank backend.RoutedIQExperts
	if bank == nil {
		fmt.Println("use per-expert projections")
	}
	// Output: use per-expert projections
}
