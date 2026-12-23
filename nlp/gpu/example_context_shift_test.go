package gpu_test

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp/gpu"
)

type countingSequence struct{ n int }

func (s *countingSequence) Len() int { return s.n }
func (s *countingSequence) Release() {}

// countingDecoder predicts token+1 in sequences of at most eight tokens.
type countingDecoder struct{}

func (countingDecoder) Ctx() int                             { return 8 }
func (countingDecoder) NewSequence() gpudecode.BatchSequence { return &countingSequence{} }
func (countingDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	out := make([]int32, len(tokens))
	for i, token := range tokens {
		seq := active[i].(*countingSequence)
		if seq.n == 8 {
			return nil, errors.New("context full")
		}
		seq.n++
		out[i] = token + 1
	}
	return out, nil
}
func (countingDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	return nil, errors.New("greedy only")
}
func (countingDecoder) Close() {}

// ExampleContextShift generates twenty tokens in an eight-token context:
// each time the context fills, the first token stays and half of the rest
// is dropped.
func ExampleContextShift() {
	sch, err := gpu.NewBatchScheduler(countingDecoder{}, gpu.BatchSchedulerConfig{})
	if err != nil {
		panic(err)
	}
	defer sch.Close()
	ctx := context.Background()
	stream, err := sch.Submit(ctx, gpu.BatchRequest{
		Prompt: []int{1, 2}, MaxNew: 20,
		ContextShift: &gpu.ContextShift{Keep: 1},
	})
	if err != nil {
		panic(err)
	}
	var out []int
	for {
		token, err := stream.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			panic(err)
		}
		out = append(out, token)
	}
	fmt.Println(out)
	fmt.Println("shifts:", stream.ContextShifts())
	// Output:
	// [3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22]
	// shifts: 5
}
