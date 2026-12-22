package nlp

import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
)

func schemaEnum(value string) []byte { return []byte(fmt.Sprintf(`{"enum":[%q]}`, value)) }

func TestJSONSchemaCacheMaskReuse(t *testing.T) {
	vocab := []string{"/", "a", "b", `"`, "x", ""}
	cache := NewJSONSchemaCache(vocab, 16<<20)
	schema := schemaEnum("ab")
	grammar, err := JSONSchemaToGrammar(schema)
	if err != nil {
		t.Fatal(err)
	}
	oracle, err := NewGrammarGuide(grammar, vocab)
	if err != nil {
		t.Fatal(err)
	}
	var first [][]uint32
	for pass := range 2 {
		got, err := cache.SamplerAfter(schema, Greedy(), 5, "")
		if err != nil {
			t.Fatal(err)
		}
		want, err := oracle.SamplerAfter(Greedy(), 5, "")
		if err != nil {
			t.Fatal(err)
		}
		s, ref := got.(*guidedSampler), want.(*guidedSampler)
		for step, id := range []int{3, 1, 2, 3, 5} {
			raw := s.g.allowedMask(s.state)
			if pass == 0 {
				first = append(first, raw)
			} else if &raw[0] != &first[step][0] {
				t.Fatalf("mask rebuilt at step %d", step)
			}
			if !slices.Equal(s.GuidedMask(), ref.GuidedMask()) {
				t.Fatalf("different mask at step %d", step)
			}
			logits := []float64{90, 1, 1, 1, 1, 1}
			if a, b := got.Sample(slices.Clone(logits)), want.Sample(logits); a != id || b != id {
				t.Fatalf("step %d: drew %d/%d, want %d", step, a, b, id)
			}
		}
	}
	if _, err := cache.SamplerAfter(schema, Greedy(), 5, "x"); err == nil {
		t.Fatal("invalid prefix accepted")
	}
	sampler, err := cache.SamplerAfter(schema, Greedy(), 5, `"a`)
	if err != nil {
		t.Fatal(err)
	}
	if got := sampler.Sample(make([]float64, 6)); got != 2 {
		t.Fatalf("prefilled session drew %d", got)
	}
}

func TestJSONSchemaCacheConcurrent(t *testing.T) {
	c := NewJSONSchemaCache([]string{`"`, "a", "b", ""}, 16<<20)
	spec := []byte(`{"enum":["a","b"]}`)
	start := make(chan struct{})
	guides := make(chan *GrammarGuide, 32)
	var wg sync.WaitGroup
	for i := range cap(guides) {
		wg.Go(func() {
			<-start
			g, err := c.guide(spec)
			if err != nil {
				t.Error(err)
				return
			}
			guides <- g
			s, err := c.SamplerAfter(spec, Greedy(), 3, `"`)
			if err != nil {
				t.Error(err)
				return
			}
			want := 1 + i%2
			logits := make([]float64, 4)
			logits[want] = 1
			for _, token := range []int{want, 0, 3} {
				if got := s.Sample(slices.Clone(logits)); got != token {
					t.Errorf("drew %d want %d", got, token)
					return
				}
			}
		})
	}
	close(start)
	wg.Wait()
	close(guides)
	var first *GrammarGuide
	for g := range guides {
		if first != nil && g != first {
			t.Fatal("concurrent miss returned a different guide")
		}
		first = g
	}
	if c.recent.Len() != 1 {
		t.Fatal("guide admission count", c.recent.Len())
	}
}

func TestJSONSchemaCacheEviction(t *testing.T) {
	vocab := []string{`"`, "a", "b", "c", ""}
	a, b, d := schemaEnum("a"), schemaEnum("b"), schemaEnum("c")
	c := NewJSONSchemaCache(vocab, 16<<20)
	load := func(schema []byte) *GrammarGuide {
		t.Helper()
		g, e := c.guide(schema)
		if e != nil {
			t.Fatal(e)
		}
		return g
	}
	oldA := load(a)
	c.limit = 2 * c.bytes
	oldB := load(b)
	active, err := c.SamplerAfter(b, Greedy(), 4, `"`)
	if err != nil {
		t.Fatal(err)
	}
	if load(a) != oldA {
		t.Fatal("lost A before eviction")
	}
	load(d)
	if c.entries[string(b)] != nil || c.entries[string(a)] == nil || c.bytes > c.limit {
		t.Fatal("wrong LRU eviction")
	}
	if got := active.Sample(make([]float64, len(vocab))); got != 2 {
		t.Fatalf("evicted session drew %d", got)
	}
	if load(b) == oldB {
		t.Fatal("evicted guide was retained")
	}
	large := schemaEnum(strings.Repeat("x", 100))
	load(large)
	if len(c.entries) != 1 || c.bytes > c.limit {
		t.Fatal("a larger schema did not evict both smaller entries")
	}
	before := c.bytes
	if _, err := c.guide([]byte(`{"$ref":"unknown"}`)); err == nil {
		t.Fatal("invalid schema accepted")
	}
	if c.bytes != before || len(c.entries) != 1 || c.pending != nil {
		t.Fatal("compile error changed retained entries")
	}
	tiny := NewJSONSchemaCache(vocab, 1)
	if _, err := tiny.SamplerAfter(a, Greedy(), 4, ""); err != nil || tiny.bytes != 0 || len(tiny.entries) != 0 {
		t.Fatal("oversized guide handling", err)
	}
}

func TestJSONSchemaCacheVocabularyIsolation(t *testing.T) {
	for _, tc := range []struct {
		vocab []string
		want  int
	}{{[]string{`"`, "a", "b"}, 1}, {[]string{"b", `"`, "a"}, 2}} {
		c := NewJSONSchemaCache(tc.vocab, 8<<20)
		sampler, err := c.SamplerAfter(schemaEnum("a"), Greedy(), -1, `"`)
		if err != nil {
			t.Fatal(err)
		}
		if got := sampler.Sample(make([]float64, 3)); got != tc.want {
			t.Fatalf("vocabulary %v drew %d, want %d", tc.vocab, got, tc.want)
		}
	}
}
