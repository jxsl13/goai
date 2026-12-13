package backend_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
)

func ExampleRoPEProfile() {
	profile := backend.RoPEProfile{Channels: 4, Factors: []float64{1, 2}, Gain: 1.25}
	inv, gain, err := profile.Frequencies(8, 16)
	if err != nil {
		panic(err)
	}
	fmt.Println(inv, gain)
	// Output: [1 0.125] 1.25
}
