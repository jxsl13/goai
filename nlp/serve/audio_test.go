package serve

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

type testAudioEngine func(context.Context, AudioRequest) (Stream, error)

func (e testAudioEngine) SubmitAudio(ctx context.Context, r AudioRequest) (Stream, error) {
	return e(ctx, r)
}

func ExampleAudio() {
	var engine AudioEngine = testAudioEngine(func(_ context.Context, r AudioRequest) (Stream, error) {
		fmt.Println(len(r.Samples), "samples")
		return &testStream{ids: []int{'a'}}, nil
	})
	cfg := Audio{Engine: engine, Start: "<|audio_start|>", End: "<|audio_end|>"}
	_, err := cfg.Engine.SubmitAudio(context.Background(), AudioRequest{Samples: make([]float32, 16000)})
	if err != nil {
		panic(err)
	}
	// Output: 16000 samples
}

func TestAudioChat(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("chatml")
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	text := testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
		t.Fatal("unexpected text request")
		return nil, nil
	})
	speech := testAudioEngine(func(_ context.Context, r AudioRequest) (Stream, error) {
		calls++
		if !strings.HasSuffix(bytesTokenizer{}.Decode(r.Prompt), "before<AS>") || !strings.HasPrefix(bytesTokenizer{}.Decode(r.Suffix), "<AE>after") || len(r.Samples) != 160 || r.CachePrompt != nil || r.ContextShift != nil {
			t.Fatalf("invalid audio request %+v", r)
		}
		return &testImageStream{testStream{ids: []int{'a', 'b', '>', 'o', 'k'}}, 77}, nil
	})
	cfg := Config{Model: "asr", Context: 512, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl, Engine: text,
		Audio: &Audio{TranscriptStart: new(int('>')), Engine: speech, Start: "<AS>", End: "<AE>"}}
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	wav := make([]byte, 44+320)
	copy(wav, "RIFF....WAVEfmt ")
	binary.LittleEndian.PutUint32(wav[4:], uint32(len(wav)-8))
	wav[16], wav[20], wav[22], wav[32], wav[34] = 16, 1, 1, 2, 16
	binary.LittleEndian.PutUint32(wav[24:], 16000)
	binary.LittleEndian.PutUint32(wav[28:], 32000)
	copy(wav[36:], "data")
	binary.LittleEndian.PutUint32(wav[40:], 320)
	part := fmt.Sprintf(`{"type":"input_audio","input_audio":{"format":"wav","data":%q}}`, base64.StdEncoding.EncodeToString(wav))
	body := fmt.Sprintf(`{"model":"asr","messages":[{"role":"user","content":[{"type":"text","text":"before"},%s,{"type":"text","text":"after"}]}],"max_tokens":5}`, part)
	w := post(h, "/v1/chat/completions", body)
	var reply struct{ Usage usage }
	if w.Code != http.StatusOK || json.Unmarshal(w.Body.Bytes(), &reply) != nil || reply.Usage.PromptTokens != 77 || reply.Usage.CompletionTokens != 5 || !strings.Contains(w.Body.String(), `"content":"ok"`) || calls != 1 {
		t.Fatal(w.Code, w.Body.String())
	}
	for _, bad := range []string{
		strings.Replace(body, part, part+","+part, 1),
		strings.Replace(body, "user", "assistant", 1),
		strings.Replace(body, "wav", "mp3", 1),
		strings.Replace(body, part, `{"type":"input_audio","input_audio":{"format":"wav","data":"!!!"}}`, 1),
		strings.Replace(body, part, `{"type":"input_audio","input_audio":{"format":"wav","data":"AAAA"}}`, 1),
		strings.Replace(body, `"max_tokens":5`, `"logprobs":true`, 1),
	} {
		if w := post(h, "/v1/chat/completions", bad); w.Code != 400 || calls != 1 {
			t.Errorf("status %d calls %d %s", w.Code, calls, w.Body.String())
		}
	}
}
