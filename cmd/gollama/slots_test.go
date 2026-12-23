package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

// fakeSlotEngine generates the tokens 100, 101, ... and records prompts.
type fakeSlotEngine struct {
	mu      sync.Mutex
	prompts [][]int
}

type fakeSlotStream struct{ left, next int }

func (s *fakeSlotStream) Next(context.Context) (int, error) {
	if s.left == 0 {
		return 0, io.EOF
	}
	s.left--
	s.next++
	return s.next - 1, nil
}

func (e *fakeSlotEngine) Submit(_ context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	e.mu.Lock()
	e.prompts = append(e.prompts, slices.Clone(req.Prompt))
	e.mu.Unlock()
	return &fakeSlotStream{left: req.MaxNew, next: 100}, nil
}

func drain(t *testing.T, s serve.Stream) {
	t.Helper()
	for {
		if _, err := s.Next(context.Background()); err != nil {
			if err != io.EOF {
				t.Fatal(err)
			}
			return
		}
	}
}

func slotAction(t *testing.T, h http.Handler, id, action, body string) (int, map[string]any) {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/slots/"+id+"?action="+action, strings.NewReader(body)))
	var out map[string]any
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	return rec.Code, out
}

// TestSlotSaveRestoreErase follows llama-server's slot actions: a slot
// keeps the tokens of its last request, save writes them, restore
// evaluates them again into another slot, and erase forgets them.
func TestSlotSaveRestoreErase(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "slots")
	fake := &fakeSlotEngine{}
	slots, err := newSlotEngine(fake, 2, 64, "model-a", dir)
	if err != nil {
		t.Fatal(err)
	}
	h := withProperties(http.NotFoundHandler(), serverProperties{slots: slots})
	prompt := []int{1, 2, 3}
	stream, err := slots.Submit(context.Background(), gpu.BatchRequest{Prompt: prompt, MaxNew: 2})
	if err != nil {
		t.Fatal(err)
	}
	drain(t, stream)
	want := []int{1, 2, 3, 100, 101}
	if !slices.Equal(slots.slots[0].tokens, want) || slots.slots[0].busy {
		t.Fatalf("slot 0 %+v", slots.slots[0])
	}
	code, out := slotAction(t, h, "0", "save", `{"filename":"a.bin"}`)
	if code != http.StatusOK || out["n_saved"] != float64(5) || out["n_written"] != float64(8+4+7+4+20) || out["id_slot"] != float64(0) {
		t.Fatalf("save: %d %v", code, out)
	}
	code, out = slotAction(t, h, "1", "restore", `{"filename":"a.bin"}`)
	if code != http.StatusOK || out["n_restored"] != float64(5) || out["n_read"] != float64(43) {
		t.Fatalf("restore: %d %v", code, out)
	}
	if last := fake.prompts[len(fake.prompts)-1]; !slices.Equal(last, want) || !slices.Equal(slots.slots[1].tokens, want) {
		t.Fatalf("restore evaluated %v, slot 1 %v", last, slots.slots[1].tokens)
	}
	// The next request with that prefix takes slot 1.
	slots.mu.Lock()
	slots.slots[0].tokens = []int{9}
	if id := slots.pick([]int{1, 2, 3, 100, 7}); id != 1 {
		t.Errorf("picked slot %d for the restored prefix", id)
	}
	slots.mu.Unlock()
	if code, out = slotAction(t, h, "1", "erase", ``); code != http.StatusOK || out["n_erased"] != float64(5) || slots.slots[1].tokens != nil {
		t.Fatalf("erase: %d %v", code, out)
	}

	other, err := newSlotEngine(fake, 1, 64, "model-b", dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := other.restore(context.Background(), 0, "a.bin"); err == nil || !strings.Contains(err.Error(), `saved by model "model-a"`) {
		t.Errorf("other model: %v", err)
	}
	small, _ := newSlotEngine(fake, 1, 5, "model-a", dir)
	if _, err := small.restore(context.Background(), 0, "a.bin"); err == nil {
		t.Error("restored more tokens than the context")
	}
	if err := os.WriteFile(filepath.Join(dir, "junk.bin"), []byte("GOAISLT1\xff\xff\xff\xff"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		id, action, body string
		code             int
	}{
		{"0", "restore", `{"filename":"junk.bin"}`, http.StatusBadRequest},
		{"0", "restore", `{"filename":"missing.bin"}`, http.StatusBadRequest},
		{"0", "save", `{"filename":"../x"}`, http.StatusBadRequest},
		{"0", "save", `{"filename":"a/b"}`, http.StatusBadRequest},
		{"0", "save", `{"filename":""}`, http.StatusBadRequest},
		{"0", "save", `{"filename":".."}`, http.StatusBadRequest},
		{"0", "save", `{"filename":"x\ny"}`, http.StatusBadRequest},
		{"2", "erase", ``, http.StatusBadRequest},
		{"x", "erase", ``, http.StatusBadRequest},
		{"0", "drop", ``, http.StatusBadRequest},
	} {
		if code, out := slotAction(t, h, c.id, c.action, c.body); code != c.code {
			t.Errorf("%s %s %s: %d %v", c.id, c.action, c.body, code, out)
		}
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(dir), "x")); !os.IsNotExist(err) {
		t.Error("a file escaped --slot-save-path")
	}

	// A running request keeps its slot busy.
	ctx, cancel := context.WithCancel(context.Background())
	busy, err := slots.Submit(ctx, gpu.BatchRequest{Prompt: []int{5}, MaxNew: 3})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := busy.Next(ctx); err != nil {
		t.Fatal(err)
	}
	slots.mu.Lock()
	running := -1
	for i, s := range slots.slots {
		if s.busy {
			running = i
		}
	}
	slots.mu.Unlock()
	if code, _ := slotAction(t, h, string(rune('0'+running)), "erase", ``); running < 0 || code != http.StatusConflict {
		t.Fatalf("erasing the running slot %d: %d", running, code)
	}
	// Ending the request returns the slot with what it evaluated.
	cancel()
	for {
		slots.mu.Lock()
		s := slots.slots[running]
		slots.mu.Unlock()
		if !s.busy {
			if !slices.Equal(s.tokens, []int{5, 100}) {
				t.Fatalf("cancelled slot tokens %v", s.tokens)
			}
			break
		}
	}

	if code, _ := slotAction(t, withProperties(http.NotFoundHandler(), serverProperties{}), "0", "erase", ``); code != http.StatusNotImplemented {
		t.Fatalf("without --slot-save-path: %d", code)
	}
}

type batchStreamEngine struct{}

func (batchStreamEngine) Submit(context.Context, gpu.BatchRequest) (serve.Stream, error) {
	return &gpu.BatchStream{}, nil
}

// TestSlotStreamKeepsSchedulerCounts keeps the scheduler stream's methods
// that fill usage.prompt_tokens_details and completion_tokens_details.
func TestSlotStreamKeepsSchedulerCounts(t *testing.T) {
	slots, err := newSlotEngine(batchStreamEngine{}, 1, 64, "m", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stream, err := slots.Submit(ctx, gpu.BatchRequest{Prompt: []int{1}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := stream.(interface{ CachedPromptTokens() int }); !ok {
		t.Error("CachedPromptTokens hidden")
	}
	if _, ok := stream.(interface{ SpeculationStats() nlp.SpecStats }); !ok {
		t.Error("SpeculationStats hidden")
	}
	if _, ok := stream.(interface {
		NextToken(context.Context) (gpu.BatchToken, error)
	}); !ok {
		t.Error("NextToken hidden")
	}
}

func TestSlotAlreadyCancelledAtSubmit(t *testing.T) {
	slots, err := newSlotEngine(&fakeSlotEngine{}, 1, 64, "test", t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for range 20 {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		stream, err := slots.Submit(ctx, gpu.BatchRequest{Prompt: []int{1}, MaxNew: 1})
		if err != nil {
			t.Fatal(err)
		}
		drain(t, stream)
		if err := slots.claim(0); err != nil {
			t.Fatal(err)
		}
		slots.release(0, nil, false)
	}
}
