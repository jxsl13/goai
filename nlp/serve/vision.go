package serve

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	_ "image/gif"  // decode GIF image parts
	_ "image/jpeg" // decode JPEG image parts
	_ "image/png"  // decode PNG image parts
	"io"
	"io/fs"
	"math"
	"net/http"
	"strings"

	"github.com/jxsl13/goai/nlp/gpu"
)

// Vision serves image input, as llama-server's --mmproj: a chat message can
// carry an image as an OpenAI image_url part with a base64 data URL (PNG,
// JPEG or GIF). One image per request is supported.
type Vision struct {
	// Engine generates from a prompt with an image.
	Engine ImageEngine
	// Start and End are the template text around the image, such as
	// Qwen's "<|vision_start|>" and "<|vision_end|>".
	Start, End string
	// MaxBytes bounds a chat request's body. Zero allows 32 MiB.
	MaxBytes int64
	// MaxPixels bounds an image's width times height before it is decoded.
	// Zero allows 50 million.
	MaxPixels int
	// Media, when set, serves "file://" image URLs, read by their path
	// relative to it, as llama-server's --media-path. Use os.Root.FS so
	// links cannot leave the directory. Files are limited to MaxBytes.
	Media fs.FS
	// Remote, when set, downloads http(s) image URLs, at most 10 MiB each.
	// RemoteImageClient builds llama-server's client, which reaches only
	// public addresses.
	Remote *http.Client
}

// ImageRequest is a generation request whose prompt contains one image.
// BatchRequest.Prompt holds the tokens before the image, Suffix those after
// it; ContextShift, Logprobs and CachePrompt do not apply.
type ImageRequest struct {
	gpu.BatchRequest
	// Suffix holds the prompt tokens after the image, starting with the
	// tokens of Vision.End.
	Suffix []int
	// Image is the decoded picture.
	Image image.Image
}

// ImageEngine admits image requests. A returned stream that implements
// PromptTokens() int reports the prompt length including the image.
type ImageEngine interface {
	SubmitImage(context.Context, ImageRequest) (Stream, error)
}

// imageSentinel marks an image in rendered chat text. It is not a control
// token, and chat text that contains it is refused.
const imageSentinel = "⁣goai-image⁣"

// imageInput is the image of a prepared request and the prompt after it.
type imageInput struct {
	image  image.Image
	suffix []int
}

func (v *Vision) maxBytes() int64 {
	if v.MaxBytes > 0 {
		return v.MaxBytes
	}
	return 32 << 20
}

func (v *Vision) maxPixels() int {
	if v.MaxPixels > 0 {
		return v.MaxPixels
	}
	return 50_000_000
}

// messageContent marks the image position without decoding pixels.
// Validate the image count and message roles before allocating an image.
func (s *server) messageContent(raw json.RawMessage) (string, *string, error) {
	if len(raw) == 0 || raw[0] != '[' {
		text, err := messageText(raw)
		if strings.Contains(text, imageSentinel) {
			return "", nil, fmt.Errorf("text contains a reserved marker")
		}
		return text, nil, err
	}
	var parts []struct {
		Type     string  `json:"type"`
		Text     *string `json:"text"`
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
	var url *string
	for _, part := range parts {
		switch {
		case part.Type == "text" && part.Text != nil && part.ImageURL == nil:
			if strings.Contains(*part.Text, imageSentinel) {
				return "", nil, fmt.Errorf("text contains a reserved marker")
			}
			joined.WriteString(*part.Text)
		case part.Type == "image_url" && part.ImageURL != nil && part.Text == nil:
			if s.cfg.Vision == nil {
				return "", nil, fmt.Errorf("image input is not supported; start the server with a multimodal projector (--mmproj)")
			}
			if url != nil {
				return "", nil, fmt.Errorf("only one image per request is supported")
			}
			url = &part.ImageURL.URL
			joined.WriteString(imageSentinel)
		default:
			return "", nil, fmt.Errorf("only text and image_url parts are supported")
		}
	}
	content := joined.String()
	if url == nil && strings.Contains(content, imageSentinel) {
		return "", nil, fmt.Errorf("text contains a reserved marker")
	}
	return content, url, nil
}

// decodeImage decodes a base64 data URL or a media file after checking
// its dimensions.
func (v *Vision) decodeImage(ctx context.Context, url string) (image.Image, error) {
	var data []byte
	if name, ok := strings.CutPrefix(url, "file://"); ok {
		var err error
		if data, err = v.readMedia(name); err != nil {
			return nil, err
		}
	} else if strings.HasPrefix(url, "http://") || strings.HasPrefix(url, "https://") {
		var err error
		if data, err = v.fetchImage(ctx, url); err != nil {
			return nil, err
		}
	} else {
		rest, ok := strings.CutPrefix(url, "data:")
		if !ok {
			return nil, fmt.Errorf("image_url must be a base64 data URL, a file:// URL or an http(s) URL")
		}
		meta, payload, ok := strings.Cut(rest, ",")
		if !ok || !strings.HasSuffix(meta, ";base64") {
			return nil, fmt.Errorf("image_url must be a base64 data URL, a file:// URL or an http(s) URL")
		}
		var err error
		if data, err = base64.StdEncoding.DecodeString(payload); err != nil {
			return nil, fmt.Errorf("image_url: %w", err)
		}
	}
	config, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("image_url: %w", err)
	}
	if config.Width <= 0 || config.Height <= 0 || config.Width > v.maxPixels()/config.Height {
		return nil, fmt.Errorf("image_url: %dx%d pixels exceed the limit of %d", config.Width, config.Height, v.maxPixels())
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("image_url: %w", err)
	}
	return img, nil
}

// readMedia reads a file:// image below Media.
func (v *Vision) readMedia(name string) ([]byte, error) {
	if v.Media == nil {
		return nil, fmt.Errorf("file:// URLs are not allowed unless --media-path is specified")
	}
	if !fs.ValidPath(name) || name == "." {
		return nil, fmt.Errorf("file path is not allowed: %q", name)
	}
	// Check the directory entry before opening devices or named pipes.
	info, err := fs.Stat(v.Media, name)
	if err != nil {
		return nil, fmt.Errorf("file does not exist or cannot be opened: %q", name)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("file cannot be read: %q", name)
	}
	limit := v.maxBytes()
	if info.Size() > limit {
		return nil, fmt.Errorf("file %q exceeds %d bytes", name, limit)
	}
	file, err := v.Media.Open(name)
	if err != nil {
		return nil, fmt.Errorf("file does not exist or cannot be opened: %q", name)
	}
	defer file.Close()
	// Recheck the opened file and bound reads even if it changes after Stat.
	if opened, err := file.Stat(); err != nil || !opened.Mode().IsRegular() {
		return nil, fmt.Errorf("file cannot be read: %q", name)
	}
	data, err := io.ReadAll(io.LimitReader(file, min(limit, math.MaxInt64-1)+1))
	if err != nil {
		return nil, fmt.Errorf("file cannot be read: %q", name)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("file %q exceeds %d bytes", name, limit)
	}
	return data, nil
}

// splitImagePrompt tokenizes rendered chat text around its one image.
func (s *server) splitImagePrompt(text string) (prefix, suffix []int, err error) {
	before, after, ok := strings.Cut(text, imageSentinel)
	if !ok || strings.Contains(after, imageSentinel) {
		return nil, nil, fmt.Errorf("only one image per request is supported")
	}
	v := s.cfg.Vision
	return s.cfg.Tokenizer.EncodeSpecial(before + v.Start), s.cfg.Tokenizer.EncodeSpecial(v.End + after), nil
}
