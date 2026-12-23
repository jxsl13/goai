package gpu

import (
	"context"
	"fmt"
)

// While a client runs a tool, the scheduler can evaluate the part of the next
// prompt that is already known.
func ExampleBatchScheduler_Prefill() {
	scheduler, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		panic(err)
	}
	defer scheduler.Close()

	if err := scheduler.Prefill(BatchRequest{Prompt: []int{1, 2, 3, 4}}); err != nil {
		panic(err)
	}
	// A request never waits for more than one step of it.
	stream, err := scheduler.Submit(context.Background(), BatchRequest{Prompt: []int{1, 2, 3, 4, 5}, MaxNew: 1})
	if err != nil {
		panic(err)
	}
	token, err := stream.Next(context.Background())
	fmt.Println(token, err)
	// Output: 6 <nil>
}
