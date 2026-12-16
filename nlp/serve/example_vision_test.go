package serve_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"net/http/httptest"
	"strings"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

// wordStream emits the bytes of one word.
type wordStream struct{ word []byte }

func (s *wordStream) Next(context.Context) (int, error) {
	if len(s.word) == 0 {
		return 0, io.EOF
	}
	b := s.word[0]
	s.word = s.word[1:]
	return int(b), nil
}

// describeSize answers with the image's dimensions; a real engine runs a
// vision projector and a decoder (llama.go --mmproj).
type describeSize struct{}

func (describeSize) SubmitImage(_ context.Context, req serve.ImageRequest) (serve.Stream, error) {
	b := req.Image.Bounds()
	return &wordStream{[]byte(fmt.Sprintf("%dx%d", b.Dx(), b.Dy()))}, nil
}

func (describeSize) Submit(context.Context, gpu.BatchRequest) (serve.Stream, error) {
	return &wordStream{[]byte("text")}, nil
}

// ExampleVision accepts an OpenAI image_url part in a chat message.
func ExampleVision() {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		panic(err)
	}
	h, err := serve.New(serve.Config{
		Model: "qwen", Context: 512, Vocabulary: 256, Tokenizer: byteTokens{}, Template: tpl, Engine: describeSize{},
		Vision: &serve.Vision{Engine: describeSize{}, Start: "<|vision_start|>", End: "<|vision_end|>"},
	})
	if err != nil {
		panic(err)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewGray(image.Rect(0, 0, 32, 24))); err != nil {
		panic(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	body := fmt.Sprintf(`{"model":"qwen","max_tokens":8,"messages":[{"role":"user","content":[
		{"type":"image_url","image_url":{"url":%q}},{"type":"text","text":"How big is it?"}]}]}`, url)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
	var reply struct {
		Choices []struct{ Message struct{ Content string } }
	}
	if err := json.Unmarshal(w.Body.Bytes(), &reply); err != nil {
		panic(err)
	}
	fmt.Println(reply.Choices[0].Message.Content)
	// Output: 32x24
}

// ExampleImageEngine calls an image engine directly with a request whose
// prompt surrounds the picture.
func ExampleImageEngine() {
	var engine serve.ImageEngine = describeSize{}
	stream, err := engine.SubmitImage(context.Background(), serve.ImageRequest{
		BatchRequest: gpu.BatchRequest{Prompt: byteTokens{}.Encode("<|vision_start|>"), MaxNew: 8},
		Suffix:       byteTokens{}.Encode("<|vision_end|>size?"),
		Image:        image.NewGray(image.Rect(0, 0, 4, 3)),
	})
	if err != nil {
		panic(err)
	}
	var out []int
	for {
		token, err := stream.Next(context.Background())
		if err != nil {
			break
		}
		out = append(out, token)
	}
	fmt.Println(byteTokens{}.Decode(out))
	// Output: 4x3
}

// ExampleImageRequest shows the parts of an image request: the text before
// the image in Prompt, the text after it in Suffix.
func ExampleImageRequest() {
	req := serve.ImageRequest{
		BatchRequest: gpu.BatchRequest{Prompt: byteTokens{}.Encode("look: <|vision_start|>"), MaxNew: 16},
		Suffix:       byteTokens{}.Encode("<|vision_end|> what is it?"),
		Image:        image.NewGray(image.Rect(0, 0, 8, 8)),
	}
	fmt.Println(len(req.Prompt), len(req.Suffix), req.Image.Bounds().Dx())
	// Output: 22 26 8
}

// RemoteImageClient fetches http(s) image URLs from public addresses only,
// unless private addresses are allowed, as llama-server's
// --media-allow-private-urls.
func ExampleRemoteImageClient() {
	vision := &serve.Vision{Remote: serve.RemoteImageClient(false)}
	fmt.Println(vision.Remote.Timeout)
	// Output: 10s
}
