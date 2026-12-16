package serve

import (
	"context"
	"encoding/base64"
	"fmt"

	"github.com/jxsl13/goai/audio"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Audio enables one OpenAI input_audio WAV part per chat request.
type Audio struct {
	// TranscriptStart, when set, hides the generated language header
	// through this token in ordinary chat output. Usage includes it.
	TranscriptStart *int
	Engine          AudioEngine // Engine receiving the decoded waveform.
	Start, End      string      // Template markers immediately around projected rows.
	MaxBytes        int64       // Maximum request body size. Zero selects 32 MiB.
}

// AudioRequest carries a mono 16 kHz waveform between two text spans.
type AudioRequest struct {
	gpu.BatchRequest           // Prompt contains the tokens preceding the audio.
	Suffix           []int     // Text tokens after the audio.
	Samples          []float32 // Mono waveform at audio.SampleRate.
}

// AudioEngine accepts audio requests. A stream may implement PromptTokens()
// to include the projected rows in the reported usage.
type AudioEngine interface {
	SubmitAudio(context.Context, AudioRequest) (Stream, error)
}

type inputAudio struct {
	Format string `json:"format"`
	Data   string `json:"data"`
}

func (a *inputAudio) decode() ([]float32, error) {
	if a.Format != "wav" || a.Data == "" {
		return nil, fmt.Errorf("input_audio requires base64 data and format wav")
	}
	data, err := base64.StdEncoding.Strict().DecodeString(a.Data)
	if err != nil {
		return nil, fmt.Errorf("input_audio: %w", err)
	}
	samples, err := audio.DecodeWAV(data)
	if err != nil {
		return nil, fmt.Errorf("input_audio: %w", err)
	}
	return samples, nil
}
