package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func ExampleMaskedSampleDraw() {
	draw := gpudecode.MaskedSampleDraw{Row: 3, Temperature: 0.8, TopK: 40, TopP: 0.9, MinP: 0.03, Uniform: 0.25}
	fmt.Println(draw.Row, draw.TopK, draw.TopP, draw.MinP)
	// Output: 3 40 0.9 0.03
}

func ExampleMaskedSampleResult() {
	result := gpudecode.MaskedSampleResult{Token: 42, Logit: 4, Peak: 5}
	// The offset from the peak is the same in logit and logprob space.
	fmt.Println(result.Token, result.Logit-result.Peak)
	// Output: 42 -1
}

func ExampleLogitPatch() {
	draw := gpudecode.MaskedSampleDraw{Row: 0, Temperature: 0.8, TopP: 0.9}
	draw.Patches = []gpudecode.LogitPatch{{ID: 42, Score: 3.25}}
	fmt.Println(draw.Patches[0].ID, draw.Patches[0].Score)
	// Output: 42 3.25
}
