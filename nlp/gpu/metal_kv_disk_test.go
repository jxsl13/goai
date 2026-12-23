package gpu

import (
	"bytes"
	"container/list"
	"os"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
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
	got, ok := c.load(key, 4)
	if !ok || !bytes.Equal(got, page) {
		t.Fatalf("queued page loaded as %v, %v", got, ok)
	}
	// A cap that drops the entry also drops the queued copy.
	c.maxBytes = 1
	c.mu.Lock()
	c.trimLocked()
	c.mu.Unlock()
	if _, ok := c.load(key, 4); ok || c.has(key) {
		t.Fatal("a trimmed queued page is still served")
	}
}

// A state is not copied from device memory while the writer is behind.
func TestMetalKVDiskBoundsQueuedBytes(t *testing.T) {
	c := &metalKVDisk{
		dir: t.TempDir(), pageBytes: 4,
		entries: map[metalKVHash]*list.Element{}, pending: map[metalKVHash]*metalKVDiskWrite{},
		queue: make(chan *metalKVDiskWrite, 4), done: make(chan struct{}),
	}
	next := metalKVHash{9}
	if !c.accepts(next, 2*metalKVDiskPendingBytes, false) {
		t.Fatal("an idle writer refuses a large state")
	}
	c.store(metalKVHash{1}, []byte{1, 2, 3, 4}, false)
	c.store(metalKVHash{2}, []byte{5, 6, 7, 8}, false)
	c.mu.Lock()
	c.forgetLocked(metalKVHash{2}) // the writer skips it
	c.mu.Unlock()
	if c.accepts(metalKVHash{1}, 4, true) || c.accepts(next, metalKVDiskPendingBytes, false) ||
		!c.accepts(next, metalKVDiskPendingBytes-8, false) || !c.accepts(next, metalKVDiskPendingBytes, true) {
		t.Fatalf("wrong decision with %d bytes queued", c.waiting)
	}
	go c.writer()
	c.close()
	if c.waiting != 0 || c.accepts(next, 4, true) {
		t.Fatalf("%d bytes still queued after closing", c.waiting)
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
	if got, ok := c.load(metalKVHash{2}, 4); !ok || got[0] != 2 {
		t.Fatal("missing last page")
	}
}

func TestMetalKVDiskQ8PrefillNamespace(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: map[string]gguf.QuantTensor{}}}
	for _, tc := range []struct {
		name            string
		outputs, inputs int
		want            string
	}{
		{"output.weight", 2048, 10944, ""},
		{"blk.0.attn_q.weight", 8192, 2048, "FP32 Q8_0 prefill v1"},
		{"blk.2.ffn_up.weight", 4096, 10944, "FP32 Q8_0 prefill v1"},
		{"blk.0.ffn_down.weight", 2048, 10944, "FP32 Q8_0 prefill v2"},
		{"blk.1.proj.weight", 1024, 10944, "FP32 Q8_0 prefill v2"},
	} {
		raw.Tensors[tc.name] = gguf.QuantTensor{Shape: tensor.Shape{tc.outputs, tc.inputs}, GGType: uint32(gguf.Q8_0)}
		if got := q8PrefillNamespace(raw); got != tc.want {
			t.Errorf("%s namespace = %q, want %q", tc.name, got, tc.want)
		}
		delete(raw.Tensors, tc.name)
	}
}
