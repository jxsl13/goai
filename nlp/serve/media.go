package serve

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"strings"
)

// mediaSentinel marks a media part in rendered chat text. It is not a control
// token, and chat text that contains it is refused.
const mediaSentinel = "⁣goai-image⁣"

type mediaPart struct {
	url   string
	audio *inputAudio
}

// mediaInput holds one decoded media part and the tokens after it.
type mediaInput struct {
	samples []float32
	image   image.Image
	suffix  []int
}

// messageContent marks the media position without decoding the payload.
// Validate the count and message roles before allocating decoded media.
func (s *server) messageContent(raw json.RawMessage) (string, *mediaPart, error) {
	if len(raw) == 0 || raw[0] != '[' {
		text, err := messageText(raw)
		if strings.Contains(text, mediaSentinel) {
			return "", nil, fmt.Errorf("text contains a reserved marker")
		}
		return text, nil, err
	}
	var parts []struct {
		Type     string      `json:"type"`
		Text     *string     `json:"text"`
		Audio    *inputAudio `json:"input_audio"`
		ImageURL *struct {
			URL    string `json:"url"`
			Detail string `json:"detail"`
		} `json:"image_url"`
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&parts); err != nil {
		return "", nil, fmt.Errorf("expected content parts: %w", err)
	}
	var joined strings.Builder
	var media *mediaPart
	for _, part := range parts {
		switch {
		case part.Type == "text" && part.Text != nil && part.ImageURL == nil && part.Audio == nil:
			if strings.Contains(*part.Text, mediaSentinel) {
				return "", nil, fmt.Errorf("text contains a reserved marker")
			}
			joined.WriteString(*part.Text)
		case part.Type == "image_url" && part.ImageURL != nil && part.Text == nil && part.Audio == nil:
			if s.cfg.Vision == nil {
				return "", nil, fmt.Errorf("image input is not supported; start the server with a multimodal projector (--mmproj)")
			}
			if media != nil {
				return "", nil, fmt.Errorf("only one image per request is supported")
			}
			media = &mediaPart{url: part.ImageURL.URL}
			joined.WriteString(mediaSentinel)
		case part.Type == "input_audio" && part.Audio != nil && part.Text == nil && part.ImageURL == nil:
			if s.cfg.Audio == nil {
				return "", nil, fmt.Errorf("audio input is not supported; load an audio projector with --mmproj")
			}
			if media != nil {
				return "", nil, fmt.Errorf("only one media part per request is supported")
			}
			media = &mediaPart{audio: part.Audio}
			joined.WriteString(mediaSentinel)
		default:
			return "", nil, fmt.Errorf("expected a text, image_url or input_audio part")
		}
	}
	content := joined.String()
	if media == nil && strings.Contains(content, mediaSentinel) {
		return "", nil, fmt.Errorf("text contains a reserved marker")
	}
	return content, media, nil
}

// splitMediaPrompt tokenizes rendered chat text around one media part.
func (s *server) splitMediaPrompt(text, start, end string) (prefix, suffix []int, err error) {
	before, after, ok := strings.Cut(text, mediaSentinel)
	if !ok || strings.Contains(after, mediaSentinel) {
		return nil, nil, fmt.Errorf("expected exactly one media placeholder")
	}
	return s.cfg.Tokenizer.EncodeSpecial(before + start), s.cfg.Tokenizer.EncodeSpecial(end + after), nil
}
