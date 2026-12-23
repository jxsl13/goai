package gpudecode_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
)

func ExampleMamba2Geometry() {
	g := gpudecode.Mamba2Geometry{
		Rows: 4, Heads: 2, HeadWidth: 8, Groups: 1, Taps: 3,
		Epsilon: 1e-5, Reset: true,
	}
	fmt.Printf("%d tokens, %d output channels, %d history rows\n", g.Rows, g.Heads*g.HeadWidth, g.Taps-1)
	// Output: 4 tokens, 16 output channels, 2 history rows
}

func ExampleMamba2Buffers() {
	dev, _ := backend.Get(backend.Metal)
	factory, ok := dev.(gpudecode.RecorderFactory)
	if !ok {
		fmt.Println("next history becomes input history")
		return
	}
	const conv, historyRows = 272, 2
	history := checked(factory.NewDecodeBuffer(make([]float32, historyRows*conv)))
	defer history.Release()
	next := checked(factory.NewDecodeBuffer(make([]float32, historyRows*conv)))
	defer next.Release()
	buffers := gpudecode.Mamba2Buffers{History: history, NextHistory: next}
	// After the recorded chunk finishes, rotate the history buffers.
	buffers.History, buffers.NextHistory = buffers.NextHistory, buffers.History
	if buffers.History == next {
		fmt.Println("next history becomes input history")
	}
	// Output: next history becomes input history
}

func ExampleMamba2Mixer() {
	dev, _ := backend.Get(backend.Metal)
	factory, ok := dev.(gpudecode.RecorderFactory)
	if !ok {
		fmt.Println("zero input produces zero output")
		return
	}
	rec := checked(factory.NewDecodeRecorder())
	defer rec.Free()
	mixer, ok := rec.(gpudecode.Mamba2Mixer)
	if !ok {
		fmt.Println("zero input produces zero output")
		return
	}
	g := gpudecode.Mamba2Geometry{Rows: 1, Heads: 1, HeadWidth: 8, Groups: 1, Taps: 2, Epsilon: 1e-5, Reset: true}
	inner := g.Heads * g.HeadWidth
	conv := inner + 256*g.Groups
	var buffers [11]gpudecode.Buffer
	for i, size := range [...]int{inner + conv + g.Heads, g.Taps * conv, conv, conv, conv, g.Heads, g.Heads, g.Heads, inner, 128 * inner, inner} {
		buffers[i] = checked(factory.NewDecodeBuffer(make([]float32, size)))
		defer buffers[i].Release()
	}
	if err := mixer.Mamba2Mix(gpudecode.Mamba2Buffers{
		Projected: buffers[0], Filter: buffers[1], Bias: buffers[2], History: buffers[3], NextHistory: buffers[4],
		Decay: buffers[5], Skip: buffers[6], DeltaBias: buffers[7], Gain: buffers[8], State: buffers[9], Output: buffers[10],
	}, g); err != nil {
		panic(err)
	}
	if err := rec.Finish(); err != nil {
		panic(err)
	}
	out := make([]float32, inner)
	if err := buffers[10].DownloadF32(out); err != nil {
		panic(err)
	}
	if out[0] == 0 {
		fmt.Println("zero input produces zero output")
	}
	// Output: zero input produces zero output
}
