package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func ExampleNucleusDraw() {
	draw := gpudecode.NucleusDraw{Row: 3, Temperature: 0.8, TopP: 0.9, Uniform: 0.25}
	fmt.Println(draw.Row, draw.TopP)
	// Output: 3 0.9
}

func ExampleNucleusResult() {
	result := gpudecode.NucleusResult{Token: 42, Logit: 4, Peak: 5}
	// The offset from the peak is the same in logit and logprob space.
	fmt.Println(result.Token, result.Logit-result.Peak)
	// Output: 42 -1
}
