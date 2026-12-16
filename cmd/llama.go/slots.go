package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/jxsl13/goai/internal/atomicfile"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

// slotFileMagic starts a llama.go slot file. llama.go keeps KV pages in a
// prefix cache shared by all requests rather than in fixed slots, so a
// slot file holds the slot's tokens; restoring it evaluates them again,
// which leaves their KV in the prefix cache for the next request.
const slotFileMagic = "GOAISLT1"

// slotEngine assigns requests to llama-server's numbered slots and
// remembers each slot's tokens for POST /slots/{id}?action=save,
// restore and erase.
type slotEngine struct {
	serve.Engine
	dir     string // --slot-save-path
	model   string
	context int

	mu    sync.Mutex
	slots []slotState
}

type slotState struct {
	busy     bool
	tokens   []int
	lastUsed time.Time
}

func newSlotEngine(engine serve.Engine, slots, context int, model, dir string) (*slotEngine, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("llama.go: --slot-save-path: %w", err)
	}
	return &slotEngine{Engine: engine, dir: dir, model: model, context: context, slots: make([]slotState, max(slots, 1))}, nil
}

// pick chooses an idle slot as llama-server does: the one whose tokens
// share the longest prefix with the prompt, else the least recently used.
// It returns -1 when every slot is busy. s.mu is held.
func (s *slotEngine) pick(prompt []int) int {
	best, bestShared := -1, 0
	for i := range s.slots {
		slot := &s.slots[i]
		if slot.busy {
			continue
		}
		shared := 0
		for shared < len(slot.tokens) && shared < len(prompt) && slot.tokens[shared] == prompt[shared] {
			shared++
		}
		if best < 0 || shared > bestShared || shared == bestShared && slot.lastUsed.Before(s.slots[best].lastUsed) {
			best, bestShared = i, shared
		}
	}
	return best
}

// Submit runs the request and records its tokens in the slot it took.
func (s *slotEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	s.mu.Lock()
	id := s.pick(req.Prompt)
	if id >= 0 {
		s.slots[id].busy = true
	}
	s.mu.Unlock()
	stream, err := s.Engine.Submit(ctx, req)
	if err != nil || id < 0 {
		if id >= 0 {
			s.finish(id, nil, false)
		}
		return stream, err
	}
	r := &recordedStream{inner: stream, engine: s, slot: id, tokens: append([]int(nil), req.Prompt...)}
	r.stop = context.AfterFunc(ctx, r.end)
	if batch, ok := stream.(*gpu.BatchStream); ok {
		// Keep the cache and speculation counts serve reads from it.
		return &batchRecordedStream{BatchStream: batch, rec: r}, nil
	}
	return r, nil
}

// batchRecordedStream records a scheduler stream and keeps its other
// methods, such as CachedPromptTokens and SpeculationStats.
type batchRecordedStream struct {
	*gpu.BatchStream
	rec *recordedStream
}

func (b *batchRecordedStream) Next(ctx context.Context) (int, error) {
	token, err := b.BatchStream.Next(ctx)
	b.rec.record(token, err)
	return token, err
}

func (b *batchRecordedStream) NextToken(ctx context.Context) (gpu.BatchToken, error) {
	token, err := b.BatchStream.NextToken(ctx)
	b.rec.record(token.ID, err)
	return token, err
}

func (s *slotEngine) finish(id int, tokens []int, keep bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	slot := &s.slots[id]
	slot.busy, slot.lastUsed = false, time.Now()
	if keep {
		slot.tokens = nil
		// A context shift dropped tokens the file could not restore.
		if len(tokens) < s.context {
			slot.tokens = tokens
		}
	}
}

// recordedStream collects a request's generated tokens and returns its
// slot when the stream ends or the request's context does.
type recordedStream struct {
	inner  serve.Stream
	engine *slotEngine
	slot   int
	stop   func() bool
	once   sync.Once
	mu     sync.Mutex
	tokens []int
	done   bool
}

func (r *recordedStream) Next(ctx context.Context) (int, error) {
	token, err := r.inner.Next(ctx)
	r.record(token, err)
	return token, err
}

func (r *recordedStream) record(token int, err error) {
	switch {
	case err == nil:
		r.mu.Lock()
		// Once the context fills, finish will discard this history.
		if len(r.tokens) < r.engine.context {
			r.tokens = append(r.tokens, token)
		}
		r.mu.Unlock()
	default:
		// Only the consumer can read stop. An already-cancelled
		// context can invoke end before AfterFunc returns.
		r.stop()
		r.mu.Lock()
		r.done = errors.Is(err, io.EOF)
		r.mu.Unlock()
		r.end()
	}
}

func (r *recordedStream) end() {
	r.once.Do(func() {
		r.mu.Lock()
		tokens, done := r.tokens, r.done
		r.mu.Unlock()
		// A cancelled request keeps the tokens it evaluated, as a slot does.
		r.engine.finish(r.slot, tokens, done || len(tokens) > 0)
	})
}

// validSlotFilename accepts a plain file name, as llama-server's
// fs_validate_filename: no directories, no control characters.
func validSlotFilename(name string) bool {
	if name == "" || len(name) > 255 || name == "." || name == ".." || !utf8.ValidString(name) ||
		strings.ContainsAny(name, `/\:`) || strings.TrimSpace(name) != name {
		return false
	}
	for _, r := range name {
		if unicode.IsControl(r) {
			return false
		}
	}
	return true
}

type slotError struct {
	status int
	msg    string
}

func (e slotError) Error() string { return e.msg }

// claim marks an idle slot busy for an action.
func (s *slotEngine) claim(id int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if id < 0 || id >= len(s.slots) {
		return slotError{http.StatusBadRequest, "Invalid slot ID"}
	}
	if s.slots[id].busy {
		return slotError{http.StatusConflict, "Slot is busy"}
	}
	s.slots[id].busy = true
	return nil
}

func (s *slotEngine) release(id int, tokens []int, set bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.slots[id].busy = false
	if set {
		s.slots[id].tokens = tokens
	}
}

func (s *slotEngine) save(id int, filename string) (map[string]any, error) {
	if err := s.claim(id); err != nil {
		return nil, err
	}
	s.mu.Lock()
	tokens := s.slots[id].tokens
	s.mu.Unlock()
	defer s.release(id, nil, false)
	start := time.Now()
	var written int64
	err := atomicfile.Write(filepath.Join(s.dir, filename), func(f *os.File) error {
		w := bufio.NewWriter(f)
		header := make([]byte, 0, len(slotFileMagic)+8+len(s.model))
		header = append(header, slotFileMagic...)
		header = binary.LittleEndian.AppendUint32(header, uint32(len(s.model)))
		header = append(header, s.model...)
		header = binary.LittleEndian.AppendUint32(header, uint32(len(tokens)))
		body := make([]byte, 0, 4*len(tokens))
		for _, t := range tokens {
			body = binary.LittleEndian.AppendUint32(body, uint32(int32(t)))
		}
		if _, err := w.Write(header); err != nil {
			return err
		}
		if _, err := w.Write(body); err != nil {
			return err
		}
		written = int64(len(header) + len(body))
		return w.Flush()
	})
	if err != nil {
		return nil, err
	}
	return map[string]any{"id_slot": id, "filename": filename, "n_saved": len(tokens), "n_written": written,
		"timings": map[string]float64{"save_ms": float64(time.Since(start).Microseconds()) / 1000}}, nil
}

func (s *slotEngine) readSlotFile(filename string) ([]int, int64, error) {
	data, err := os.ReadFile(filepath.Join(s.dir, filename))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, 0, slotError{http.StatusBadRequest, "failed to restore slot: file not found"}
		}
		return nil, 0, err
	}
	bad := slotError{http.StatusBadRequest, "failed to restore slot: not a llama.go slot file"}
	if len(data) < len(slotFileMagic)+8 || string(data[:len(slotFileMagic)]) != slotFileMagic {
		return nil, 0, bad
	}
	rest := data[len(slotFileMagic):]
	nameLen := uint64(binary.LittleEndian.Uint32(rest))
	rest = rest[4:]
	if nameLen > uint64(len(rest))-4 {
		return nil, 0, bad
	}
	if name := string(rest[:nameLen]); name != s.model {
		return nil, 0, slotError{http.StatusBadRequest, fmt.Sprintf("failed to restore slot: file was saved by model %q, not %q", name, s.model)}
	}
	rest = rest[nameLen:]
	count := uint64(binary.LittleEndian.Uint32(rest))
	rest = rest[4:]
	if count*4 != uint64(len(rest)) {
		return nil, 0, bad
	}
	if count >= uint64(s.context) {
		return nil, 0, slotError{http.StatusBadRequest, fmt.Sprintf("failed to restore slot: %d tokens exceed the context of %d", count, s.context)}
	}
	tokens := make([]int, count)
	for i := range tokens {
		tokens[i] = int(int32(binary.LittleEndian.Uint32(rest[4*i:])))
	}
	return tokens, int64(len(data)), nil
}

func (s *slotEngine) restore(ctx context.Context, id int, filename string) (map[string]any, error) {
	tokens, read, err := s.readSlotFile(filename)
	if err != nil {
		return nil, err
	}
	if err := s.claim(id); err != nil {
		return nil, err
	}
	start := time.Now()
	restored := false
	defer func() { s.release(id, tokens, restored) }()
	if len(tokens) > 0 {
		// Evaluate the tokens so their KV pages enter the prefix cache.
		cache := true
		stream, err := s.Engine.Submit(ctx, gpu.BatchRequest{Prompt: tokens, MaxNew: 1, CachePrompt: &cache, DisableSpeculation: true})
		if err != nil {
			return nil, err
		}
		for {
			if _, err := stream.Next(ctx); err != nil {
				if !errors.Is(err, io.EOF) {
					return nil, err
				}
				break
			}
		}
	}
	restored = true
	return map[string]any{"id_slot": id, "filename": filename, "n_restored": len(tokens), "n_read": read,
		"timings": map[string]float64{"restore_ms": float64(time.Since(start).Microseconds()) / 1000}}, nil
}

func (s *slotEngine) erase(id int) (map[string]any, error) {
	if err := s.claim(id); err != nil {
		return nil, err
	}
	s.mu.Lock()
	n := len(s.slots[id].tokens)
	s.mu.Unlock()
	s.release(id, nil, true)
	return map[string]any{"id_slot": id, "n_erased": n}, nil
}

// serveSlotAction answers POST /slots/{id}?action=save|restore|erase.
func (s *slotEngine) serveSlotAction(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.Atoi(r.PathValue("id"))
	if err != nil {
		writeSlotError(w, http.StatusBadRequest, "invalid_request_error", "Invalid slot ID")
		return
	}
	var body struct {
		Filename string `json:"filename"`
	}
	action := r.URL.Query().Get("action")
	if action == "save" || action == "restore" {
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
			writeSlotError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON body: "+err.Error())
			return
		}
		if !validSlotFilename(body.Filename) {
			writeSlotError(w, http.StatusBadRequest, "invalid_request_error", "Invalid filename")
			return
		}
	}
	var result map[string]any
	switch action {
	case "save":
		result, err = s.save(id, body.Filename)
	case "restore":
		result, err = s.restore(r.Context(), id, body.Filename)
	case "erase":
		result, err = s.erase(id)
	default:
		writeSlotError(w, http.StatusBadRequest, "invalid_request_error", "Invalid action")
		return
	}
	var e slotError
	switch {
	case errors.As(err, &e):
		writeSlotError(w, e.status, "invalid_request_error", e.msg)
	case err != nil:
		writeSlotError(w, http.StatusInternalServerError, "server_error", err.Error())
	default:
		writeJSONResponse(w, http.StatusOK, result)
	}
}

func writeSlotError(w http.ResponseWriter, status int, kind, message string) {
	writeJSONResponse(w, status, map[string]any{"error": map[string]any{"code": status, "message": message, "type": kind}})
}
