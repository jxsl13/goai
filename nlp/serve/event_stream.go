package serve

import (
	"context"
	"io"
	"net/http"
	"sync"
	"time"
)

// withPings serializes idle comments with complete SSE frames and flushes.
// Active streams update last without resetting a timer for every token.
func withPings(ctx context.Context, cancel context.CancelFunc, w http.ResponseWriter, interval time.Duration, send func(choice) error) (func(choice) error, func()) {
	var mu sync.Mutex
	var timer *time.Timer
	last := time.Now()
	mu.Lock()
	timer = time.AfterFunc(interval, func() {
		mu.Lock()
		defer mu.Unlock()
		if timer == nil || ctx.Err() != nil {
			return
		}
		if remaining := interval - time.Since(last); remaining > 0 {
			timer.Reset(remaining)
			return
		}
		if _, err := io.WriteString(w, ":\n\n"); err != nil || http.NewResponseController(w).Flush() != nil {
			cancel()
			return
		}
		last = time.Now()
		timer.Reset(interval)
	})
	mu.Unlock()

	emit := func(c choice) error {
		mu.Lock()
		defer mu.Unlock()
		err := send(c)
		last = time.Now()
		return err
	}
	// Wait for any in-flight comment before terminal frames or handler exit.
	stop := func() {
		mu.Lock()
		defer mu.Unlock()
		if timer != nil {
			timer.Stop()
			timer = nil
		}
	}
	return emit, stop
}
