package gpu

import (
	"bytes"
	"container/list"
	"testing"
)

// A page queued for writing is served from memory: an evicted page can be
// needed again before the writer reaches it.
func TestMetalKVDiskServesQueuedPages(t *testing.T) {
	c := &metalKVDisk{
		dir: t.TempDir(), pageBytes: 4,
		entries: map[metalKVHash]*list.Element{}, pending: map[metalKVHash][]byte{},
		queue: make(chan metalKVDiskWrite, 4), // no writer runs
	}
	key := metalKVHash{1}
	page := []byte{1, 2, 3, 4}
	c.store(key, page, false)
	got, ok := c.load(key)
	if !ok || !bytes.Equal(got, page) {
		t.Fatalf("queued page loaded as %v, %v", got, ok)
	}
	// A cap that drops the entry also drops the queued copy.
	c.maxBytes = 1
	c.mu.Lock()
	c.trimLocked()
	c.mu.Unlock()
	if _, ok := c.load(key); ok || c.has(key) {
		t.Fatal("a trimmed queued page is still served")
	}
}
