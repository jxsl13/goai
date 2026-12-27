package gpu

import (
	"bytes"
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
)

// WithMetalKVDiskCache keeps prompt pages that the paged KV pool evicts in
// files under dir, and loads them back for a later prompt with the same
// prefix, also after a restart. maxBytes caps the model subdirectory (oldest files
// go first; zero or less is unlimited). Only prefixes of at least minTokens
// are stored or loaded. The cache needs paged KV. For Qwen3.5 it also keeps
// the recurrent state at prompt ends and known branches, and restores a
// prefix only up to such a state.
func WithMetalKVDiskCache(dir string, maxBytes int64, minTokens int) MetalBatchOption {
	return func(cfg *metalBatchConfig) {
		cfg.disk = &metalKVDiskConfig{dir: dir, maxBytes: maxBytes, minTokens: minTokens}
	}
}

type metalKVDiskConfig struct {
	dir       string
	maxBytes  int64
	minTokens int
}

// metalKVDiskVersion changes whenever the file layout or the page content
// for the same key changes.
const metalKVDiskVersion = "goai metal kv disk v2"

var metalKVDiskMagic = [8]byte{'G', 'O', 'A', 'I', 'K', 'V', '1', '\n'}

// Evicted data waits in memory for the writer. A recurrent state can take
// tens of MiB, so the queue is bounded by size as well as by length.
const metalKVDiskPendingBytes = 256 << 20

// metalKVDiskHeader is magic, namespace, page key, payload length and CRC32C.
const metalKVDiskHeader = 8 + sha256.Size + sha256.Size + 8 + 4

var pageCRC = crc32.MakeTable(crc32.Castagnoli)

// byteRangeBuffer is the shared-storage access the disk cache needs.
type byteRangeBuffer interface {
	DownloadBytesRange(offset int, dst []byte) error
	UploadBytesRange(offset int, src []byte) error
}

type metalKVDisk struct {
	dir        string
	namespace  metalKVHash
	maxBytes   int64
	minPages   int
	pageBytes  int    // bytes of one page over every attention layer, K and V
	partBytes  [2]int // bytes of one page in one K and one V slab
	stateBytes int    // bytes of one recurrent state, zero without one

	mu      sync.Mutex
	entries map[metalKVHash]*list.Element     // stored or queued pages, oldest first
	pending map[metalKVHash]*metalKVDiskWrite // queued pages not yet written
	order   list.List
	used    int64
	waiting int // bytes of queued data
	queue   chan *metalKVDiskWrite
	done    chan struct{}
	closed  bool
	// scratch for loads, used under the decoder lock
	page []byte
}

type metalKVDiskEntry struct {
	key  metalKVHash
	size int64
	used bool // stored or needed in this run
}

type metalKVDiskWrite struct {
	key  metalKVHash
	data []byte
}

// A fused matrix can include individually narrow projections. Mixed batches
// can also reach the FP32 tile width across several short sequences.
func q8PrefillNamespace(raw *gguf.RawFileHandle) string {
	version := ""
	for name, t := range raw.Tensors {
		if t.GGType != uint32(gguf.Q8_0) || len(t.Shape) != 2 || !strings.HasPrefix(name, "blk.") {
			continue
		}
		// A group of projections with this input width can be fused into
		// the 2,048-output shape that uses the original reduction again.
		if t.Shape[1] == 10944 && t.Shape[0] <= 2048 {
			return "FP32 Q8_0 prefill v2"
		}
		version = "FP32 Q8_0 prefill v1"
	}
	return version
}

// metalKVNamespace identifies the KV a model computes for a token prefix:
// the checkpoint, attention layout, control vector and ordered adapter
// weights. Per-request adapter scales enter through rootFor.
func metalKVNamespace(raw *gguf.RawFileHandle, d *Decoder, config metalBatchConfig) (metalKVHash, error) {
	model, err := ggufKVIdentity(raw)
	if err != nil {
		return metalKVHash{}, err
	}
	digest := sha256.New()
	digest.Write([]byte(metalKVDiskVersion))
	digest.Write(model[:])
	var word [8]byte
	// The context is sized to the free memory of a launch, so it is not part
	// of the key. Where it selects rotary factors, their values are.
	context := 0
	if d.mla {
		context = d.maxLen // it also selects how a prompt is evaluated
	}
	for _, v := range []int{metalKVPageTokens, d.kvDim, len(d.blocks), context} {
		binary.LittleEndian.PutUint64(word[:], uint64(v))
		digest.Write(word[:])
	}
	for i, layer := range d.blocks {
		if layer.dnet == nil {
			binary.LittleEndian.PutUint64(word[:], uint64(i))
			digest.Write(word[:])
		}
	}
	if version := q8PrefillNamespace(raw); version != "" {
		dev, _ := metalFactory()
		if q8, ok := dev.(interface{ SupportsF32Q8Prefill() bool }); ok && q8.SupportsF32Q8Prefill() {
			digest.Write([]byte(version))
		}
	}
	if d.fastCachedAttention {
		digest.Write([]byte("fast cached attention"))
		if d.mlaStreamPrefill {
			// Shorter contexts still replay the original streamed-prefill policy.
			if !d.mlaLongPrefill {
				digest.Write([]byte("streamed MLA prefill v1"))
			} else {
				digest.Write([]byte("streamed MLA prefill v2"))
			}
			if config.mlaPrefillRows > metalBatchTile {
				// Including the sampling row can change the preceding KV rows.
				if d.maxLen >= mlaStreamMinKeys {
					digest.Write([]byte("wide MLA query tiles v3"))
				} else {
					digest.Write([]byte("wide MLA query tiles v2"))
				}
				binary.LittleEndian.PutUint64(word[:], uint64(config.mlaPrefillRows))
				digest.Write(word[:])
			}
		}
	}
	if d.metalKVLayout.q8 {
		// Q8 pages hold other bytes than binary16 pages of the same prefix.
		digest.Write([]byte("q8 pages"))
	}
	if d.metalKVLayout.q4Values {
		digest.Write([]byte("q4 values"))
	}
	writeUint := func(v uint64) {
		binary.LittleEndian.PutUint64(word[:], v)
		digest.Write(word[:])
	}
	var scratch [4096]byte
	writeFloats := func(values []float32) {
		writeUint(uint64(len(values)))
		for len(values) > 0 {
			n := min(len(values), len(scratch)/4)
			for i, x := range values[:n] {
				binary.LittleEndian.PutUint32(scratch[4*i:], math.Float32bits(x))
			}
			digest.Write(scratch[:4*n])
			values = values[n:]
		}
	}
	if d.qwen35 != nil {
		digest.Write([]byte("FP32 recurrent state v1"))
		state, history := d.qwen35.checkpointSizes()
		writeUint(uint64(state))
		writeUint(uint64(history))
	}
	writeFloats([]float32{d.rotaryGain, d.posDiv})
	writeFloats(d.invHost)
	writeUint(uint64(len(config.controlVector)))
	for _, direction := range config.controlVector {
		writeFloats(direction)
	}
	for _, a := range config.lora {
		writeUint(math.Float64bits(a.adapter.Alpha))
		writeUint(uint64(len(a.adapter.Pairs)))
		for _, name := range a.adapter.Names() {
			writeUint(uint64(len(name)))
			digest.Write([]byte(name))
			pair := a.adapter.Pairs[name]
			writeUint(uint64(pair.Rank()))
			writeFloats(pair.A.Storage().F32())
			writeFloats(pair.B.Storage().F32())
		}
	}
	var key metalKVHash
	digest.Sum(key[:0])
	return key, nil
}

// A persistent hit skips model evaluation. Hash every tensor, including
// edits outside Fingerprint's samples, and the effective model settings.
func ggufKVIdentity(raw *gguf.RawFileHandle) (metalKVHash, error) {
	fingerprint, err := raw.Fingerprint()
	if err != nil {
		return metalKVHash{}, err
	}
	digest := sha256.New()
	digest.Write(fingerprint[:])
	names := make([]string, 0, len(raw.Tensors))
	for name := range raw.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	// Metadata overrides such as RoPE scaling can change the computed KV
	// without changing the original GGUF bytes.
	arch, _ := raw.Metadata["general.architecture"].(string)
	settings := make(map[string]any)
	for name, v := range raw.Metadata {
		if strings.HasPrefix(name, arch+".") || name == "general.architecture" {
			settings[name] = v
		}
	}
	if err := json.NewEncoder(digest).Encode(settings); err != nil {
		return metalKVHash{}, err
	}
	sums := make([]metalKVHash, len(names))
	parallel.Rows(len(names), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			sums[i] = sha256.Sum256(raw.Tensors[names[i]].Data)
		}
	})
	var word [8]byte
	for i, name := range names {
		binary.LittleEndian.PutUint64(word[:], uint64(len(name)))
		digest.Write(word[:])
		digest.Write([]byte(name))
		digest.Write(sums[i][:])
	}
	var key metalKVHash
	digest.Sum(key[:0])
	return key, nil
}

func newMetalKVDisk(cfg *metalKVDiskConfig, namespace metalKVHash, p *metalPagedKV, kvDim, stateBytes int) (*metalKVDisk, error) {
	if cfg.dir == "" {
		return nil, errors.New("nlp/gpu: KV disk cache needs a directory")
	}
	if cfg.minTokens < 0 {
		return nil, errors.New("nlp/gpu: negative KV disk cache minimum")
	}
	layers := 0
	for _, slab := range p.slabs {
		if len(slab) == 0 {
			continue
		}
		layers++
		for _, b := range slab {
			if _, ok := b.(byteRangeBuffer); !ok {
				return nil, errors.New("nlp/gpu: KV disk cache needs byte access to the KV pages")
			}
		}
	}
	var partBytes [2]int
	pageBytes := 0
	for part := range p.layout.parts() {
		partBytes[part] = p.layout.partBytes(kvDim, part)
		pageBytes += layers * partBytes[part]
	}
	c := &metalKVDisk{
		dir:        filepath.Join(cfg.dir, hex.EncodeToString(namespace[:16])),
		namespace:  namespace,
		maxBytes:   cfg.maxBytes,
		minPages:   max(1, metalKVPages(cfg.minTokens)),
		partBytes:  partBytes,
		pageBytes:  pageBytes,
		stateBytes: stateBytes,
		entries:    make(map[metalKVHash]*list.Element),
		pending:    make(map[metalKVHash]*metalKVDiskWrite),
		queue:      make(chan *metalKVDiskWrite, 32),
		done:       make(chan struct{}),
	}
	if err := os.MkdirAll(c.dir, 0o700); err != nil {
		return nil, fmt.Errorf("nlp/gpu: KV disk cache: %w", err)
	}
	if err := c.scan(); err != nil {
		return nil, err
	}
	go c.writer()
	return c, nil
}

// scan indexes the files of earlier runs, oldest first. Temporary files
// may belong to another live process and are never indexed.
func (c *metalKVDisk) scan() error {
	files, err := os.ReadDir(c.dir)
	if err != nil {
		return fmt.Errorf("nlp/gpu: KV disk cache: %w", err)
	}
	type found struct {
		key  metalKVHash
		size int64
		mod  time.Time
	}
	var list []found
	for _, f := range files {
		name := f.Name()
		raw, err := hex.DecodeString(name)
		if err != nil || len(raw) != sha256.Size || !f.Type().IsRegular() {
			continue
		}
		info, err := f.Info()
		if err != nil || info.Size() != int64(metalKVDiskHeader+c.pageBytes) &&
			(c.stateBytes == 0 || info.Size() != int64(metalKVDiskHeader+c.stateBytes)) {
			continue
		}
		list = append(list, found{metalKVHash(raw), info.Size(), info.ModTime()})
	}
	slices.SortFunc(list, func(a, b found) int { return a.mod.Compare(b.mod) })
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, f := range list {
		c.entries[f.key] = c.order.PushBack(&metalKVDiskEntry{key: f.key, size: f.size})
		c.used += f.size
	}
	c.trimLocked()
	return nil
}

func (c *metalKVDisk) path(key metalKVHash) string {
	return filepath.Join(c.dir, hex.EncodeToString(key[:]))
}

func (c *metalKVDisk) has(key metalKVHash) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.entries[key] != nil
}

// accepts reports whether store would queue size bytes for key, so that
// the caller can skip the copy out of device memory.
func (c *metalKVDisk) accepts(key metalKVHash, size int, wait bool) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.closed && c.entries[key] == nil && (wait || c.waiting == 0 || c.waiting+size <= metalKVDiskPendingBytes)
}

// store queues a copy of a page or state. Without wait it drops the copy
// rather than stall the decoder when the writer is behind.
func (c *metalKVDisk) store(key metalKVHash, data []byte, wait bool) {
	c.mu.Lock()
	if c.closed || c.entries[key] != nil {
		c.mu.Unlock()
		return
	}
	w := &metalKVDiskWrite{key, data}
	if !wait {
		select {
		case c.queue <- w:
		default:
			c.mu.Unlock()
			return
		}
	}
	size := int64(metalKVDiskHeader + len(data))
	c.waiting += len(data)
	c.pending[key] = w
	c.entries[key] = c.order.PushBack(&metalKVDiskEntry{key, size, true})
	c.used += size
	c.trimLocked()
	c.mu.Unlock()
	if wait {
		// The writer takes c.mu to forget failed writes, so send unlocked.
		c.queue <- w
	}
}

func (c *metalKVDisk) writer() {
	defer close(c.done)
	header := make([]byte, metalKVDiskHeader)
	for w := range c.queue {
		c.mu.Lock()
		current := c.pending[w.key] == w
		if !current {
			c.waiting -= len(w.data)
		}
		c.mu.Unlock()
		if !current {
			continue
		}
		copy(header, metalKVDiskMagic[:])
		copy(header[8:], c.namespace[:])
		copy(header[8+sha256.Size:], w.key[:])
		binary.LittleEndian.PutUint64(header[8+2*sha256.Size:], uint64(len(w.data)))
		binary.LittleEndian.PutUint32(header[metalKVDiskHeader-4:], crc32.Checksum(w.data, pageCRC))
		err := writeKVDiskFile(c.path(w.key), header, w.data)
		c.mu.Lock()
		c.waiting -= len(w.data)
		// Trimming may have removed or replaced this write while the
		// temporary file was being filled. The single writer owns rename.
		if c.pending[w.key] != w {
			if err == nil {
				os.Remove(c.path(w.key))
			}
		} else if err != nil {
			c.forgetLocked(w.key)
		} else {
			delete(c.pending, w.key)
		}
		c.mu.Unlock()
	}
}

func writeKVDiskFile(path string, header, data []byte) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".goai-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	_, err = f.Write(header)
	if err == nil {
		_, err = f.Write(data)
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err == nil {
		err = os.Rename(tmp, path)
	}
	if err != nil {
		os.Remove(tmp)
	}
	return err
}

func (c *metalKVDisk) forget(key metalKVHash) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.forgetLocked(key)
}

func (c *metalKVDisk) forgetLocked(key metalKVHash) {
	if e := c.entries[key]; e != nil {
		c.used -= e.Value.(*metalKVDiskEntry).size
		c.order.Remove(e)
		delete(c.entries, key)
		delete(c.pending, key)
	}
}

// trimLocked drops the oldest pages, including pending writes.
func (c *metalKVDisk) trimLocked() {
	for c.maxBytes > 0 && c.used > c.maxBytes && c.order.Len() > 0 {
		e := c.order.Front()
		entry := e.Value.(*metalKVDiskEntry)
		c.forgetLocked(entry.key)
		os.Remove(c.path(entry.key))
	}
}

// load reads a stored page or state of the given size. A missing, short or
// foreign file is removed from the index and reported as a miss. The next
// load may overwrite the result.
func (c *metalKVDisk) load(key metalKVHash, size int) ([]byte, bool) {
	c.mu.Lock()
	if w := c.pending[key]; w != nil {
		c.order.MoveToBack(c.entries[key])
		c.mu.Unlock()
		return w.data, true
	}
	c.mu.Unlock()
	f, err := os.Open(c.path(key))
	if err != nil {
		c.forget(key)
		return nil, false
	}
	defer f.Close()
	var buf []byte
	if size == c.pageBytes {
		if c.page == nil {
			c.page = make([]byte, metalKVDiskHeader+size)
		}
		buf = c.page
	} else {
		// Do not keep tens of MiB for the next recurrent state.
		buf = make([]byte, metalKVDiskHeader+size)
	}
	if _, err := io.ReadFull(f, buf); err != nil ||
		!bytes.Equal(buf[:8], metalKVDiskMagic[:]) ||
		!bytes.Equal(buf[8:8+sha256.Size], c.namespace[:]) ||
		!bytes.Equal(buf[8+sha256.Size:8+2*sha256.Size], key[:]) ||
		binary.LittleEndian.Uint64(buf[8+2*sha256.Size:]) != uint64(size) ||
		binary.LittleEndian.Uint32(buf[metalKVDiskHeader-4:]) != crc32.Checksum(buf[metalKVDiskHeader:], pageCRC) {
		c.forget(key)
		os.Remove(c.path(key))
		return nil, false
	}
	c.keep(key)
	now := time.Now()
	os.Chtimes(c.path(key), now, now)
	return buf[metalKVDiskHeader:], true
}

// keep makes a stored page or state the last to be trimmed. It reports
// whether there is one.
func (c *metalKVDisk) keep(key metalKVHash) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	e := c.entries[key]
	if e == nil {
		return false
	}
	e.Value.(*metalKVDiskEntry).used = true
	c.order.MoveToBack(e)
	return true
}

// close writes the queued pages, stops the writer and leaves the order of
// use in the file times for the next start.
func (c *metalKVDisk) close() {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return
	}
	c.closed = true
	close(c.queue)
	c.mu.Unlock()
	<-c.done
	now := time.Now()
	for e := c.order.Front(); e != nil; e = e.Next() {
		if entry := e.Value.(*metalKVDiskEntry); entry.used {
			now = now.Add(time.Microsecond)
			os.Chtimes(c.path(entry.key), now, now)
		}
	}
}

// readPage copies a page of every attention layer into a new buffer.
func (p *metalPagedKV) readPage(c *metalKVDisk, id uint32) ([]byte, error) {
	data := make([]byte, c.pageBytes)
	at := 0
	for layer, slab := range p.slabs {
		if len(slab) == 0 {
			continue
		}
		for v := range p.layout.parts() {
			buf, offset := p.pageSpan(layer, id, v, c.partBytes[v])
			if err := buf.(byteRangeBuffer).DownloadBytesRange(offset, data[at:at+c.partBytes[v]]); err != nil {
				return nil, err
			}
			at += c.partBytes[v]
		}
	}
	return data, nil
}

func (p *metalPagedKV) writePage(c *metalKVDisk, id uint32, data []byte) error {
	at := 0
	for layer, slab := range p.slabs {
		if len(slab) == 0 {
			continue
		}
		for v := range p.layout.parts() {
			buf, offset := p.pageSpan(layer, id, v, c.partBytes[v])
			if err := buf.(byteRangeBuffer).UploadBytesRange(offset, data[at:at+c.partBytes[v]]); err != nil {
				return err
			}
			at += c.partBytes[v]
		}
	}
	return nil
}

// reachable reports whether a prefix of this many pages can be restored.
// A page beyond the longest prefix that fits the size limit cannot. Its
// ancestors take the space instead.
func (c *metalKVDisk) reachable(pages int) bool {
	if pages == 0 {
		return false
	}
	room := c.maxBytes
	if room <= 0 {
		return true
	}
	if c.stateBytes != 0 {
		room -= int64(metalKVDiskHeader + c.stateBytes)
	}
	return int64(pages) <= room/int64(metalKVDiskHeader+c.pageBytes)
}

// spillPage stores a cached page. Errors only lose the copy.
func (b *batchedMetalDecoder) spillPage(entry *metalCachedPage, wait bool) {
	c := b.disk
	if c == nil || !c.reachable(entry.diskDepth) || !c.accepts(entry.key, c.pageBytes, wait) {
		return
	}
	data, err := b.paged.readPage(c, entry.page)
	if err == nil {
		c.store(entry.key, data, wait)
	}
}

// loadDiskPrefix extends the cached chain of prefix with stored pages, as
// long as a page can be taken without evicting the chain itself. It loads
// nothing unless the stored run saves at least the configured minimum.
func (b *batchedMetalDecoder) loadDiskPrefix(prefix []int, loraKey string) {
	c, p := b.disk, b.paged
	if c == nil {
		return
	}
	key := p.rootFor(loraKey)
	var parent metalKVHash // the last page of the chain
	var chain []uint32
	var missing []metalKVHash
	for first := 0; first+metalKVPageTokens <= len(prefix); first += metalKVPageTokens {
		key = metalPrefixHash(key, prefix[first:first+metalKVPageTokens])
		if entry := p.byHash[key]; entry != nil {
			if len(missing) != 0 {
				break // the stored run ends where the pool's chain resumes
			}
			chain, parent = append(chain, entry.page), key
			continue
		}
		if !c.has(key) {
			break
		}
		missing = append(missing, key)
	}
	if len(missing) < c.minPages {
		return
	}
	// Grow the pool or release idle slots first, as an append would; a
	// shortfall only loads fewer pages.
	_ = b.preparePagedSpace(len(missing))
	for _, key := range missing {
		id, ok := b.takeLoadPage(chain)
		if !ok {
			return
		}
		data, found := c.load(key, c.pageBytes)
		if !found || p.writePage(c, id, data) != nil {
			p.free = append(p.free, id)
			return
		}
		entry := &metalCachedPage{key: key, parent: parent, page: id, diskDepth: len(chain) + 1}
		p.pageCache[id] = entry
		p.byHash[key] = entry
		entry.idle = p.idle.PushBack(entry)
		chain, parent = append(chain, id), key
	}
}

// takeLoadPage takes a free page, else evicts the oldest idle page unless
// it belongs to the chain being loaded, else releases the pages an idle
// slot retains, as preparePagedSpace does.
func (b *batchedMetalDecoder) takeLoadPage(chain []uint32) (uint32, bool) {
	p := b.paged
	for {
		if len(p.free) > 0 {
			return b.takePagedPage(), true
		}
		if p.idle.Len() > 0 {
			if slices.Contains(chain, p.idle.Front().Value.(*metalCachedPage).page) {
				return 0, false
			}
			return b.takePagedPage(), true
		}
		if !b.reclaimIdlePagedSlot() {
			return 0, false
		}
	}
}

// flushDisk stores what is cached and not yet on disk, for the next start.
// The size limit trims the oldest files, so the order is that of worth: the
// deepest pages first, then the states by last use, each with its pages.
func (b *batchedMetalDecoder) flushDisk() {
	if b.disk == nil || b.paged == nil {
		return
	}
	p := b.paged
	pages := slices.SortedFunc(maps.Values(p.byHash), func(x, y *metalCachedPage) int { return y.diskDepth - x.diskDepth })
	for _, entry := range pages {
		b.spillPage(entry, true)
	}
	for e := p.states.Front(); e != nil; e = e.Next() {
		b.spillCheckpoint(e.Value.(*metalCachedPage), true)
	}
}

func (b *batchedMetalDecoder) setupKVDisk(raw *gguf.RawFileHandle, config metalBatchConfig) error {
	if b.paged == nil {
		return errors.New("nlp/gpu: KV disk cache needs paged KV")
	}
	namespace, err := metalKVNamespace(raw, b.model, config)
	if err != nil {
		return fmt.Errorf("nlp/gpu: KV disk cache: %w", err)
	}
	disk, err := newMetalKVDisk(config.disk, namespace, b.paged, b.model.kvDim, int(b.model.promptSnapshotBytes()))
	if err != nil {
		return err
	}
	// Chains must hash alike across runs to find earlier files.
	b.paged.rootHash = namespace
	b.paged.diskMinPages = disk.minPages
	b.disk = disk
	return nil
}
