package serve

import (
	"cmp"
	"container/list"
	"crypto/sha256"
	"sync"

	"github.com/jxsl13/goai/nlp"
)

// guideCacheBytes bounds the compiled schema grammars one server retains.
const guideCacheBytes = 64 << 20

// guideCache keeps recently used schema guides, so requests that repeat a
// schema share its token masks. Concurrent misses for one schema compile
// once. Every server has one vocabulary, so the schema bytes are the key.
type guideCache struct {
	limit   int // bytes; zero selects guideCacheBytes
	mu      sync.Mutex
	entries map[[sha256.Size]byte]*list.Element
	recent  list.List // of *cachedGuide, most recently used first
	bytes   int
}

type cachedGuide struct {
	key   [sha256.Size]byte
	load  func() (*nlp.GrammarGuide, error)
	bytes int // zero until load has finished
}

func schemaKey(schema []byte) [sha256.Size]byte { return sha256.Sum256(schema) }

// get returns the guide for schema, calling compile at most once for
// concurrent requests. Failed compilations are not retained. An evicted
// guide stays valid for the samplers that already use it.
func (c *guideCache) get(schema []byte, compile func() (guide *nlp.GrammarGuide, bytes int, err error)) (*nlp.GrammarGuide, error) {
	key := schemaKey(schema)
	c.mu.Lock()
	e, ok := c.entries[key]
	if ok {
		c.recent.MoveToFront(e)
	} else {
		if c.entries == nil {
			c.entries = make(map[[sha256.Size]byte]*list.Element)
		}
		entry := &cachedGuide{key: key}
		e = c.recent.PushFront(entry)
		c.entries[key] = e
		entry.load = sync.OnceValues(func() (*nlp.GrammarGuide, error) {
			guide, size, err := compile()
			c.settle(e, size, err == nil)
			return guide, err
		})
	}
	c.mu.Unlock()
	return e.Value.(*cachedGuide).load()
}

// settle accounts for a compiled entry, or drops one that must not be
// retained, and evicts the least recently used guides above the limit.
func (c *guideCache) settle(e *list.Element, size int, retain bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	limit := cmp.Or(c.limit, guideCacheBytes)
	if !retain || size > limit {
		c.remove(e)
		return
	}
	e.Value.(*cachedGuide).bytes = size
	c.bytes += size
	for old := c.recent.Back(); c.bytes > limit; {
		prev := old.Prev()
		// Entries that are still compiling settle themselves.
		if old != e && old.Value.(*cachedGuide).bytes > 0 {
			c.remove(old)
		}
		old = prev
	}
}

// remove drops an entry. The caller holds c.mu.
func (c *guideCache) remove(e *list.Element) {
	entry := c.recent.Remove(e).(*cachedGuide)
	delete(c.entries, entry.key)
	c.bytes -= entry.bytes
}

// compileSchemaGuide returns a guide for schema and the bytes it can retain:
// its full mask budget, plus about 128 bytes of rule tables for each byte of
// grammar text.
func compileSchemaGuide(schema []byte, vocab []string) (*nlp.GrammarGuide, int, error) {
	grammar, err := nlp.JSONSchemaToGrammar(schema)
	if err != nil {
		return nil, 0, err
	}
	guide, err := nlp.NewGrammarGuide(grammar, vocab)
	return guide, nlp.GrammarMaskBytes + 128*len(grammar), err
}
