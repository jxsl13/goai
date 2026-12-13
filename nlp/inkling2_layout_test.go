package nlp

import (
	"github.com/jxsl13/goai/nlp/internal/inkling2"
	"github.com/jxsl13/goai/nlp/internal/inkling2test"
	"testing"
)

func TestInkling2MiniLayout(t *testing.T) {
	c, err := inkling2.ParseLayout(inkling2test.MiniMetadata())
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Physical) != 24 || len(c.Visits) != 48 {
		t.Fatalf("got %d weight layers and %d visits", len(c.Physical), len(c.Visits))
	}
	seen := make([]bool, len(c.Visits))
	sliding, full := 0, 0
	for _, v := range c.Visits {
		if seen[v.CacheSlot] {
			t.Fatalf("state slot %d is shared", v.CacheSlot)
		}
		seen[v.CacheSlot] = true
		layer := c.Physical[v.Layer]
		if layer.Heads*layer.HeadDim != 3072 || layer.KVHeads*layer.HeadDim != 1024 || layer.TopK != 8 {
			t.Fatalf("wrong projection geometry: %+v", layer)
		}
		if layer.Window == 1024 {
			sliding++
		} else {
			full++
		}
	}
	if sliding != 40 || full != 8 || c.Visits[6] != (inkling2.Visit{Layer: 6, CacheSlot: 6, Pass: 0}) ||
		c.Visits[18] != (inkling2.Visit{Layer: 6, CacheSlot: 24, Pass: 1}) ||
		c.Visits[30] != (inkling2.Visit{Layer: 6, CacheSlot: 36, Pass: 2}) ||
		c.Visits[42] != (inkling2.Visit{Layer: 18, CacheSlot: 18, Pass: -1}) {
		t.Fatalf("unexpected execution order, %d sliding and %d full: %+v", sliding, full, c.Visits)
	}
}

func TestInkling2RejectsMalformedLayout(t *testing.T) {
	for key, value := range map[string]any{
		"loop.count": uint32(1 << 31), "loop.start": uint32(7),
		"attention.head_count_kv": uint32(7), "shortconv.l_cache": uint32(1),
		"attention.sliding_window_pattern": []any{true}, "attention.value_length": uint32(256),
	} {
		t.Run(key, func(t *testing.T) {
			meta := inkling2test.MiniMetadata()
			meta[inkling2.Architecture+"."+key] = value
			if _, err := inkling2.ParseLayout(meta); err == nil {
				t.Fatalf("accepted %s = %v", key, value)
			}
		})
	}
}
