//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// aheadProbe counts the steps that were submitted early.
type aheadProbe struct {
	*batchedMetalDecoder
	submitted, calls int
}

func (d *aheadProbe) decodeAhead(seq gpudecode.BatchSequence, token int32, more bool) (int32, bool, error) {
	next, ahead, err := d.batchedMetalDecoder.decodeAhead(seq, token, more)
	d.calls++
	if ahead {
		d.submitted++
	}
	return next, ahead, err
}

type aheadServer struct {
	*BatchScheduler
	probe *aheadProbe
}

// aheadDecoder opens a fixture. Tied to its embedding table, the random Llama
// repeats few tokens, so it keeps its own output projection.
func aheadDecoder(t *testing.T, raw *gguf.RawFileHandle, slots int, options ...MetalBatchOption) *batchedMetalDecoder {
	t.Helper()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, 0, options...)
	if err != nil {
		t.Fatal(err)
	}
	b := dec.(*batchedMetalDecoder)
	t.Cleanup(b.Close)
	_, separate := raw.Tensors["output.weight"]
	if b.canDecodeAhead() == separate {
		t.Fatalf("runs ahead=%v with a separate table=%v", b.canDecodeAhead(), separate)
	}
	if separate {
		embedding := raw.Tensors["token_embd.weight"]
		dev, err := metalFactory()
		if err != nil {
			t.Fatal(err)
		}
		table, err := dev.UploadDecodeWeight(embedding.Data, embedding.GGType, embedding.Shape[0], embedding.Shape[1])
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { table.Close() })
		b.ahead.table = table
	}
	return b
}

func openAhead(t *testing.T, raw *gguf.RawFileHandle, slots int, ahead bool, mode SpeculativeMode, options ...MetalBatchOption) aheadServer {
	t.Helper()
	probe := &aheadProbe{batchedMetalDecoder: aheadDecoder(t, raw, slots, options...)}
	if !ahead {
		probe.ahead.table = nil
	}
	s, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: true, Speculative: mode})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return aheadServer{s, probe}
}

func aheadFixture(t *testing.T, arch string, ctxSize int) *gguf.RawFileHandle {
	t.Helper()
	raw := batchPrefixFixture(t, arch, ctxSize)
	if arch != "llama" {
		delete(raw.Tensors, "output.weight")
	}
	return raw
}

func (s aheadServer) submit(t *testing.T, ctx context.Context, prompt []int, limit int, stop ...int) *BatchStream {
	t.Helper()
	req := BatchRequest{Prompt: prompt, MaxNew: limit}
	if len(stop) != 0 {
		req.Options = []nlp.GenerateOption{nlp.WithEOS(stop...)}
	}
	stream, err := s.Submit(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	return stream
}

func readTokens(t *testing.T, stream *BatchStream, limit int) []int {
	t.Helper()
	var tokens []int
	for len(tokens) < limit {
		token, err := stream.Next(context.Background())
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		tokens = append(tokens, token)
	}
	return tokens
}

func (s aheadServer) reply(t *testing.T, prompt []int, limit int, stop ...int) ([]int, int) {
	t.Helper()
	stream := s.submit(t, context.Background(), prompt, limit, stop...)
	return readTokens(t, stream, limit+1), stream.CachedPromptTokens()
}

func TestSchedulerRunsAheadWithSameTokens(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = 160
	prompt := []int{8, 30, 11, 37, 21, 22, 38, 17, 25, 30, 31, 10}
	for _, arch := range []string{"llama", "qwen35"} {
		for _, layout := range []struct {
			name    string
			options []MetalBatchOption
		}{
			{"flat", nil},
			{"paged", []MetalBatchOption{WithMetalKVPoolTokens(3 * ctxSize)}},
			{"short pool", []MetalBatchOption{WithMetalKVPoolTokens(ctxSize)}},
			{"q8", []MetalBatchOption{WithMetalKVPoolTokens(3 * ctxSize), WithMetalKVQ8()}},
		} {
			for _, mode := range []SpeculativeMode{SpeculativeOff, SpeculativeAuto} {
				t.Run(arch+"/"+layout.name+"/"+string(mode), func(t *testing.T) {
					raw := aheadFixture(t, arch, ctxSize)
					slots := 3
					if layout.name == "short pool" {
						slots = 1
					}
					with := openAhead(t, raw, slots, true, mode, layout.options...)
					without := openAhead(t, raw, slots, false, mode, layout.options...)
					same := func(name string, run func(aheadServer) []int) []int {
						t.Helper()
						got, want := run(with), run(without)
						if !slices.Equal(got, want) {
							t.Fatalf("%s: got %v, want %v", name, got, want)
						}
						return want
					}

					full := same("context limit", func(s aheadServer) []int {
						tokens, _ := s.reply(t, prompt, ctxSize)
						return tokens
					})
					if len(full) != ctxSize-len(prompt) {
						t.Fatalf("reply of %d tokens", len(full))
					}
					if with.probe.submitted == 0 || mode == SpeculativeOff && with.probe.submitted < 100 {
						t.Fatalf("only %d steps ran ahead", with.probe.submitted)
					}
					if without.probe.calls != 0 {
						t.Fatal("the reference ran ahead")
					}

					// Stop wherever a token first appears.
					start := append([]int{3}, prompt...)
					reply := same("before the stop", func(s aheadServer) []int {
						tokens, _ := s.reply(t, start, 60)
						return tokens
					})
					stops := 0
					for at, stop := range reply {
						if slices.Index(reply, stop) != at {
							continue
						}
						stops++
						answer := same("stop", func(s aheadServer) []int {
							tokens, _ := s.reply(t, start, 60, stop)
							return tokens
						})
						if answer[len(answer)-1] != stop {
							t.Fatalf("reply %v does not end with %d", answer, stop)
						}
						// A chat repeats the stop token. A completion can continue without it.
						for _, cut := range []int{0, 1} {
							follow := slices.Concat(start, answer[:len(answer)-cut], []int{9, 14, 27})
							same("follow-up", func(s aheadServer) []int {
								tokens, _ := s.reply(t, follow, 12)
								return tokens
							})
						}
					}
					if stops < 4 {
						t.Fatalf("only %d stops in %v", stops, reply)
					}
					same("repeated request", func(s aheadServer) []int {
						tokens, _ := s.reply(t, prompt, 9)
						return tokens
					})
					same("continued at the last token", func(s aheadServer) []int {
						tokens, _ := s.reply(t, slices.Concat(prompt, full[:9]), 9)
						return tokens
					})
					if slots == 1 {
						return
					}
					// Another request arrives while a step is in flight.
					same("joined stream", func(s aheadServer) []int {
						first := s.submit(t, context.Background(), prompt, 60)
						tokens := readTokens(t, first, 7)
						second := s.submit(t, context.Background(), prompt[3:], 20)
						return slices.Concat(tokens, readTokens(t, second, 21), readTokens(t, first, 61))
					})
					// A cancelled stream leaves its slot usable.
					same("after a cancellation", func(s aheadServer) []int {
						ctx, cancel := context.WithCancel(context.Background())
						defer cancel()
						stream := s.submit(t, ctx, prompt[1:], 60)
						tokens := readTokens(t, stream, 6)
						cancel()
						for {
							if _, err := stream.Next(context.Background()); err != nil {
								break
							}
						}
						next, _ := s.reply(t, slices.Concat(prompt[1:], tokens), 12)
						return slices.Concat(tokens, next)
					})
				})
			}
		}
	}
}

// A follow-up that repeats the answer with its stop token starts after it.
func TestAheadKeepsTheStopToken(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			s := openAhead(t, aheadFixture(t, arch, 160), 2, true, SpeculativeOff, WithMetalKVPoolTokens(320))
			prompt := []int{8, 30, 11, 37, 21, 22, 38, 17, 25, 30, 31, 10}
			full, _ := s.reply(t, prompt, 40)
			at := 0
			for i, token := range full[:30] {
				if slices.Index(full, token) == i {
					at = i
				}
			}
			start := append([]int{7}, prompt...)
			full, _ = s.reply(t, start, 40)
			answer, _ := s.reply(t, start, 40, full[at])
			history := slices.Concat(start, answer)
			if _, cached := s.reply(t, append(history, 5, 6), 3); cached != len(history) {
				t.Fatalf("reused %d of %d tokens", cached, len(history))
			}
		})
	}
}

type failingAheadRecorder struct {
	recorder
	err error
}

func (r failingAheadRecorder) Wait() error { return errors.Join(r.recorder.Wait(), r.err) }

// A failed early step fails the request that needs it and nothing else.
func TestFailedAheadStep(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		b := aheadDecoder(t, aheadFixture(t, arch, 96), 2, WithMetalKVPoolTokens(192))
		seq, other := b.NewSequence(), b.NewSequence()
		next, err := b.Prefill([]gpudecode.BatchSequence{seq, other}, [][]int32{{5, 6, 8}, {7, 9}})
		if err != nil {
			t.Fatal(err)
		}
		failure := errors.New("step failed")
		token, ahead, err := b.decodeAhead(seq, next[0], true)
		if err != nil || !ahead {
			t.Fatalf("%s: first step: ahead=%v, %v", arch, ahead, err)
		}
		b.ahead.r = failingAheadRecorder{b.ahead.r, failure}
		if _, _, err := b.decodeAhead(seq, token, false); !errors.Is(err, failure) {
			t.Fatalf("%s: second step: %v", arch, err)
		}
		if alive := b.slots[0] == seq.(*metalBatchSequence); alive != (arch == "llama") {
			t.Fatalf("%s: slot alive=%v after the failure", arch, alive)
		}
		if _, err := b.Decode([]gpudecode.BatchSequence{other}, next[1:]); err != nil {
			t.Fatalf("%s: the other slot: %v", arch, err)
		}
	}
}
