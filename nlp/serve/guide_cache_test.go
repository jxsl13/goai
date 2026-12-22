package serve

import (
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func schemaFor(field string) *schemaSpec {
	return &schemaSpec{Schema: fmt.Appendf(nil,
		`{"type":"object","properties":{%q:{"type":"string"},"n":{"type":"integer"}},"required":[%q,"n"]}`, field, field)}
}

// schemaTokens samples n tokens from fixed, request-specific logits.
func schemaTokens(t *testing.T, sampler nlp.TokenSampler, n, seed int) []int {
	t.Helper()
	var ids []int
	for i := range n {
		logits := make([]float64, 256)
		for id := range logits {
			logits[id] = float64((id*31 + i*17 + seed*7) % 101)
		}
		ids = append(ids, sampler.Sample(logits))
	}
	return ids
}

func guideServer(limit int) *server {
	return &server{cfg: Config{Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}}, schemaGuides: guideCache{limit: limit}}
}

func TestSchemaGuideCacheMatchesFreshGuides(t *testing.T) {
	cached, fresh := guideServer(0), guideServer(1)
	var wg sync.WaitGroup
	for i := range 24 {
		wg.Go(func() {
			schema := schemaFor([]string{"alpha", "beta", "gamma"}[i%3])
			var got [2][]int
			for j, s := range []*server{cached, fresh} {
				sampler, err := s.jsonSampler(nlp.Greedy(), schema, "")
				if err != nil {
					t.Error(err)
					return
				}
				got[j] = schemaTokens(t, sampler, 40, i)
			}
			if !slices.Equal(got[0], got[1]) {
				t.Errorf("request %d: cached guide sampled %v, fresh guide %v", i, got[0], got[1])
			}
		})
	}
	wg.Wait()
	if n, m := len(cached.schemaGuides.entries), len(fresh.schemaGuides.entries); n != 3 || m != 0 {
		t.Fatalf("cached server holds %d guides, want 3; uncached server holds %d, want 0", n, m)
	}
}

func TestSchemaGuideCacheCompilesOnce(t *testing.T) {
	var c guideCache
	var compiled atomic.Int32
	compile := func() (*nlp.GrammarGuide, int, error) {
		compiled.Add(1)
		return compileSchemaGuide(schemaFor("a").Schema, nil)
	}
	guides := make([]*nlp.GrammarGuide, 16)
	var wg sync.WaitGroup
	for i := range guides {
		wg.Go(func() { guides[i], _ = c.get([]byte("a"), compile) })
	}
	wg.Wait()
	if compiled.Load() != 1 || guides[0] == nil || slices.ContainsFunc(guides, func(g *nlp.GrammarGuide) bool { return g != guides[0] }) {
		t.Fatalf("16 concurrent requests compiled the schema %d times", compiled.Load())
	}
	fail := func() (*nlp.GrammarGuide, int, error) {
		compiled.Add(1)
		return nil, 0, fmt.Errorf("bad schema")
	}
	for range 2 {
		if _, err := c.get([]byte("bad"), fail); err == nil {
			t.Fatal("compile error lost")
		}
	}
	if compiled.Load() != 3 || len(c.entries) != 1 || c.recent.Len() != 1 {
		t.Fatalf("failed compilation retained: %d calls, %d entries", compiled.Load(), len(c.entries))
	}
}

// Eviction follows recent use, keeps the byte bound, and leaves a sampler
// that already uses the evicted guide unaffected.
func TestSchemaGuideCacheEvictsWhileInUse(t *testing.T) {
	_, size, err := compileSchemaGuide(schemaFor("a").Schema, nil)
	if err != nil {
		t.Fatal(err)
	}
	s, want := guideServer(2*size), guideServer(1)
	open := func(s *server, field string) nlp.TokenSampler {
		t.Helper()
		sampler, err := s.jsonSampler(nlp.Greedy(), schemaFor(field), "")
		if err != nil {
			t.Fatal(err)
		}
		return sampler
	}
	running, reference := open(s, "b"), open(want, "b")
	if got, ref := schemaTokens(t, running, 5, 1), schemaTokens(t, reference, 5, 1); !slices.Equal(got, ref) {
		t.Fatalf("before eviction: %v, want %v", got, ref)
	}
	open(s, "a")
	open(s, "c") // evicts b
	open(s, "a") // a is now the most recent
	open(s, "d") // evicts c
	holds := func(field string) bool {
		called := false
		for e := s.schemaGuides.recent.Front(); e != nil; e = e.Next() {
			called = called || e.Value.(*cachedGuide).key == schemaKey(schemaFor(field).Schema)
		}
		return called
	}
	if holds("b") || holds("c") || !holds("a") || !holds("d") {
		t.Fatalf("cache holds a=%v b=%v c=%v d=%v, want a and d", holds("a"), holds("b"), holds("c"), holds("d"))
	}
	if s.schemaGuides.bytes != 2*size || len(s.schemaGuides.entries) != 2 {
		t.Fatalf("cache accounts %d bytes in %d entries, want %d in 2", s.schemaGuides.bytes, len(s.schemaGuides.entries), 2*size)
	}
	if got, ref := schemaTokens(t, running, 30, 2), schemaTokens(t, reference, 30, 2); !slices.Equal(got, ref) {
		t.Fatalf("after eviction: %v, want %v", got, ref)
	}
}
