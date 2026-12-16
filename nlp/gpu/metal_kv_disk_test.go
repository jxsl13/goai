package gpu

import (
	"bytes"
	"container/list"
	"os"
	"testing"
)

// A page queued for writing is served from memory: an evicted page can be
// needed again before the writer reaches it.
func TestMetalKVDiskServesQueuedPages(t *testing.T) {
	c := &metalKVDisk{
		dir: t.TempDir(), pageBytes: 4,
		entries: map[metalKVHash]*list.Element{}, pending: map[metalKVHash]*metalKVDiskWrite{},
		queue: make(chan *metalKVDiskWrite, 4), // no writer runs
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

func TestMetalKVDiskTrimBeforeWriter(t *testing.T) {
	c := &metalKVDisk{
		dir: t.TempDir(), pageBytes: 4, maxBytes: metalKVDiskHeader + 4,
		entries: map[metalKVHash]*list.Element{}, pending: map[metalKVHash]*metalKVDiskWrite{},
		queue: make(chan *metalKVDiskWrite, 4), done: make(chan struct{}),
	}
	for i := range 3 {
		c.store(metalKVHash{byte(i)}, []byte{byte(i), 2, 3, 4}, false)
	}
	go c.writer()
	c.close()
	files, err := os.ReadDir(c.dir)
	if err != nil || len(files) != 1 {
		t.Fatalf("expected one persisted page, got %d: %v", len(files), err)
	}
	if got, ok := c.load(metalKVHash{2}); !ok || got[0] != 2 {
		t.Fatal("missing last page")
	}
}
