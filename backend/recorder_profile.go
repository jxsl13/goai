package backend

import "time"

// RecorderProfileEvent measures a GPU operation in a completed command buffer.
type RecorderProfileEvent struct {
	// Label identifies the recorded operation.
	Label string
	// StartOffset is measured from the first valid event's start.
	StartOffset time.Duration
	// Ticks is the raw difference between the GPU timestamps.
	Ticks uint64
	// Duration is the calibrated elapsed time between the timestamps.
	Duration time.Duration
}

// RecorderProfile describes a completed command buffer and the timing samples it contains.
type RecorderProfile struct {
	// Events contains the operations with valid timestamp samples.
	Events []RecorderProfileEvent
	// OmittedMPS counts Metal Performance Shaders operations with internal encoders.
	OmittedMPS int
	// OmittedOverflow counts operations exceeding the recorder's sample capacity.
	OmittedOverflow int
	// OmittedUnsupported counts operations with unavailable or invalid samples.
	OmittedUnsupported int
	// TimestampFrequency is the calibrated GPU counter frequency in ticks per second.
	TimestampFrequency uint64
	// CommandDuration is the elapsed GPU time for the complete command buffer.
	CommandDuration time.Duration
	// EventSpan runs from the first valid event's start to the latest valid event's end.
	EventSpan time.Duration
}
