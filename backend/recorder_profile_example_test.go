package backend_test

import (
	"fmt"
	"time"

	"github.com/jxsl13/goai/backend"
)

func ExampleRecorderProfile() {
	profile := backend.RecorderProfile{
		CommandDuration: 15 * time.Microsecond,
		EventSpan:       10 * time.Microsecond,
		OmittedMPS:      1,
	}
	fmt.Println(profile.CommandDuration, profile.EventSpan, profile.OmittedMPS)
	// Output: 15µs 10µs 1
}

func ExampleRecorderProfileEvent() {
	event := backend.RecorderProfileEvent{
		Label:       "attention",
		StartOffset: 3 * time.Microsecond,
		Duration:    7 * time.Microsecond,
	}
	fmt.Println(event.Label, event.StartOffset+event.Duration)
	// Output: attention 10µs
}
