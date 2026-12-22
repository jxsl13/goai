package nlp

import (
	"container/list"
	"sync"
	"unsafe"
)

// JSONSchemaCache shares compiled JSON Schema grammars and their immutable
// token masks across requests using one vocabulary. Each sampler has its own
// parse state. A cache may be used concurrently and must not be copied.
type JSONSchemaCache struct {
	vocab   []string
	limit   int64
	mu      sync.Mutex
	entries map[string]*list.Element
	recent  list.List // cachedSchema values, most recently used first
	bytes   int64
	pending map[string]*schemaCompile
}

type cachedSchema struct {
	key   string
	guide *GrammarGuide
	cost  int64
}

type schemaCompile struct {
	ready chan struct{}
	guide *GrammarGuide
	err   error
}

// NewJSONSchemaCache binds a cache to vocab, which must remain unchanged.
// maxBytes budgets schema keys, compiled tables and a full mask allowance
// per retained guide. Vocabulary storage, active sessions, in-flight work
// and Go allocator overhead are separate. Nonpositive budgets disable retention.
func NewJSONSchemaCache(vocab []string, maxBytes int64) *JSONSchemaCache {
	return &JSONSchemaCache{vocab: vocab, limit: maxBytes}
}

// SamplerAfter compiles or reuses schema and returns a fresh constrained
// sampler continuing from prefix. An invalid schema is not retained.
// Eviction leaves samplers already using a guide valid.
func (c *JSONSchemaCache) SamplerAfter(schema []byte, inner TokenSampler, eosID int, prefix string) (TokenSampler, error) {
	guide, err := c.guide(schema)
	if err != nil {
		return nil, err
	}
	return guide.SamplerAfter(inner, eosID, prefix)
}

func (c *JSONSchemaCache) guide(schema []byte) (*GrammarGuide, error) {
	c.mu.Lock()
	if element := c.entries[string(schema)]; element != nil {
		c.recent.MoveToFront(element)
		guide := element.Value.(cachedSchema).guide
		c.mu.Unlock()
		return guide, nil
	}
	if flight := c.pending[string(schema)]; flight != nil {
		c.mu.Unlock()
		<-flight.ready
		return flight.guide, flight.err
	}
	key := string(schema)
	flight := &schemaCompile{ready: make(chan struct{})}
	if c.pending == nil {
		c.pending = make(map[string]*schemaCompile)
	}
	c.pending[key] = flight
	c.mu.Unlock()

	grammar, err := JSONSchemaToGrammar(schema)
	if err == nil {
		flight.guide, err = NewGrammarGuide(grammar, c.vocab)
	}
	flight.err = err
	var cost int64
	if err == nil {
		cost = int64(len(key)) + flight.guide.schemaCacheBytes()
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.pending, key)
	if len(c.pending) == 0 {
		c.pending = nil
	}
	if err == nil && cost <= c.limit {
		for c.bytes > c.limit-cost {
			victim := c.recent.Remove(c.recent.Back()).(cachedSchema)
			delete(c.entries, victim.key)
			c.bytes -= victim.cost
		}
		if c.entries == nil {
			c.entries = make(map[string]*list.Element)
		}
		c.entries[key] = c.recent.PushFront(cachedSchema{key: key, guide: flight.guide, cost: cost})
		c.bytes += cost
	}
	close(flight.ready)
	return flight.guide, err
}

// Charge backing array capacities, including the mask space a guide can
// grow into after admission. The template's state graph stays empty.
func (g *GrammarGuide) schemaCacheBytes() int64 {
	n := int64(grammarMaskCapacity)
	n += int64(unsafe.Sizeof(*g) + unsafe.Sizeof(grammarMasks{}))
	n += int64(unsafe.Sizeof(cachedSchema{}) + unsafe.Sizeof(list.Element{}))
	n += int64(cap(g.alts)) * int64(unsafe.Sizeof([]gElem{}))
	n += int64(cap(g.ruleAlts)) * int64(unsafe.Sizeof([]int{}))
	for _, ids := range g.ruleAlts {
		n += int64(cap(ids)) * int64(unsafe.Sizeof(int(0)))
	}
	for _, seq := range g.alts {
		n += int64(cap(seq)) * int64(unsafe.Sizeof(gElem{}))
		for _, elem := range seq {
			n += int64(cap(elem.ranges)) * int64(unsafe.Sizeof(runeRange{}))
		}
	}
	return n
}
