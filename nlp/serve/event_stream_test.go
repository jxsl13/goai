package serve

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

type delayedTokens chan int

func (d delayedTokens) Next(ctx context.Context) (int, error) {
	select {
	case <-ctx.Done():
		return 0, ctx.Err()
	case id, ok := <-d:
		if !ok {
			return 0, io.EOF
		}
		return id, nil
	}
}

type timedRecorder struct {
	*httptest.ResponseRecorder
	start time.Time
	pings []time.Duration
}

func (w *timedRecorder) Flush() {
	if strings.HasSuffix(w.Body.String(), ":\n\n") {
		w.pings = append(w.pings, time.Since(w.start))
	}
	w.ResponseRecorder.Flush()
}

func TestIdleSSEPing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tokens := make(delayedTokens)
		h, err := New(Config{Model: "test", Context: 512, Vocabulary: 256, Tokenizer: bytesTokenizer{}, SSEPingInterval: 10 * time.Second,
			Engine: testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) { return tokens, nil })})
		if err != nil {
			t.Fatal(err)
		}
		w := &timedRecorder{ResponseRecorder: httptest.NewRecorder(), start: time.Now()}
		r := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"model":"test","prompt":"x","stream":true,"max_tokens":3}`))
		go h.ServeHTTP(w, r)
		time.Sleep(28 * time.Second)
		tokens <- 'a'
		time.Sleep(11 * time.Second)
		close(tokens)
		synctest.Wait()
		time.Sleep(time.Minute)
		synctest.Wait()
		if want := []time.Duration{10 * time.Second, 20 * time.Second, 38 * time.Second}; !slices.Equal(w.pings, want) {
			t.Fatalf("ping times %v, want %v", w.pings, want)
		}
		if !strings.HasSuffix(w.Body.String(), "data: [DONE]\n\n") || !strings.Contains(w.Body.String(), `"text":"a"`) {
			t.Fatal(w.Body.String())
		}
	})
}

type brokenPing struct{ *httptest.ResponseRecorder }

func (brokenPing) FlushError() error { return io.ErrClosedPipe }

func TestSSEPingFailureCancelsGeneration(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		w := brokenPing{httptest.NewRecorder()}
		_, stop := withPings[choice](ctx, cancel, w, time.Second, nil)
		defer stop()
		time.Sleep(3 * time.Second)
		synctest.Wait()
		if ctx.Err() == nil || w.Body.String() != ":\n\n" {
			t.Fatalf("context %v, body %q", ctx.Err(), w.Body.String())
		}
	})
}

func BenchmarkStreamingKeepalive(b *testing.B) {
	for _, interval := range []time.Duration{0, 30 * time.Second} {
		b.Run(interval.String(), func(b *testing.B) {
			h, err := New(Config{Model: "test", Context: 512, Vocabulary: 256, Tokenizer: bytesTokenizer{}, SSEPingInterval: interval, Engine: staticEngine(strings.Repeat("x", 256))})
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				w := post(h, "/v1/completions", `{"model":"test","prompt":"x","stream":true,"max_tokens":256}`)
				if w.Code != 200 || strings.Count(w.Body.String(), "data: ") != 258 {
					b.Fatal(w.Body.String())
				}
			}
		})
	}
}
