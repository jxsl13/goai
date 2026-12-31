package gpu

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestMetalPagedPrefixLRU(t *testing.T) {
	pool := &metalPagedKV{
		layout: metalKVLayout{pages: 3, seed: 3, extent: 3}, stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	pool.addPages(3)
	decoder := &batchedMetalDecoder{paged: pool}
	input := make([]int, 2*metalKVPageTokens)
	for i := range input {
		input[i] = i%13 + 1
	}
	first, second := decoder.takePagedPage(), decoder.takePagedPage()
	pool.appendPage(0, first)
	pool.appendPage(0, second)
	entry := pool.publishPrefix(&metalBatchSequence{}, input)
	if entry.page != second || pool.idle.Len() != 0 {
		t.Fatal("an active page entered the eviction queue")
	}
	pool.trim(0, 0)
	matched, _ := pool.matchPrefix(input, false, "")
	if !slices.Equal(matched, []uint32{first, second}) || pool.idle.Len() != 2 {
		t.Fatal("released pages were not indexed in order")
	}
	altered := slices.Clone(input)
	altered[0] += 19
	if matched, _ := pool.matchPrefix(altered, false, ""); len(matched) != 0 {
		t.Fatal("a different parent block matched")
	}
	pool.appendPage(1, first)
	pool.trim(1, 0)
	fresh := decoder.takePagedPage()
	if fresh == first || fresh == second || decoder.takePagedPage() != second {
		t.Fatal("allocation must use a blank page before the least-recently-used cached page")
	}
	matched, _ = pool.matchPrefix(input, false, "")
	if !slices.Equal(matched, []uint32{first}) || pool.byHash[entry.key] != nil {
		t.Fatal("an evicted page remained visible through its hash")
	}
	pool.appendPage(0, first)
	if pool.idle.Len() != 0 || pool.refs[first] != 1 {
		t.Fatal("an acquired page remained evictable")
	}
}

func TestMetalKVReusesCommittedIdlePageWhenGrowthIsUnavailable(t *testing.T) {
	for _, warning := range []bool{false, true} {
		name := "allocation failure"
		if warning {
			name = "pressure warning"
		}
		t.Run(name, func(t *testing.T) {
			attempts := 0
			pool := &metalPagedKV{
				layout: metalKVLayout{pages: 3, seed: 1, extent: 2},
				stride: 1, pages: make([][]uint32, 1), tableHost: make([]float32, 1),
				byHash:       make(map[metalKVHash]*metalCachedPage),
				growthPaused: func() bool { return warning },
				slabs:        [][]buffer{{nil, nil}},
				alloc: func(int, int) (buffer, error) {
					attempts++
					return nil, errors.New("mock Metal allocation failure")
				},
			}
			pool.addPages(1)
			decoder := &batchedMetalDecoder{paged: pool, model: &Decoder{kvDim: 64}}
			page := decoder.takePagedPage()
			pool.appendPage(0, page)
			if entry := pool.publishPrefix(&metalBatchSequence{}, make([]int, metalKVPageTokens)); entry == nil {
				t.Fatal("could not cache a committed prefix page")
			}
			pool.trim(0, 0)
			if err := decoder.preparePagedSpace(1); err != nil {
				t.Fatalf("could not recycle a committed page: %v", err)
			}
			if got := decoder.takePagedPage(); got != page || len(pool.refs) != 1 {
				t.Fatalf("recycled page %d, want %d with one committed page", got, page)
			}
			if warning && attempts != 0 || !warning && attempts != 1 {
				t.Fatalf("warning=%t attempted %d allocations", warning, attempts)
			}
		})
	}
}

func TestMetalKVAdmissionCountsPendingAndSharedPages(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 4, extent: 2},
		stride: 4, pages: make([][]uint32, 2), tableHost: make([]float32, 8),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(4)
	d := &batchedMetalDecoder{paged: p, model: &Decoder{}}
	first := &metalBatchSequence{decoder: d, slot: 0}
	second := &metalBatchSequence{decoder: d, slot: 1}
	tokens := make([]int, 65)
	for i := range tokens {
		tokens[i] = i + 1
	}
	active := []pagedKVReservation{{seq: first, tokens: 65}}
	if d.canAdmitKV(active, tokens[:33], false, nil) {
		t.Fatal("admitted a prompt over the pool while the active prompt was still pending")
	}
	if !d.canAdmitKV(active, tokens[:32], false, nil) {
		t.Fatal("rejected a prompt that fits in the remaining page")
	}
	one, two := d.takePagedPage(), d.takePagedPage()
	p.appendPage(0, one)
	p.appendPage(0, two)
	if p.publishPrefix(first, tokens[:64]) == nil {
		t.Fatal("could not cache active prefix")
	}
	active[0].tokens = 64
	if d.canAdmitKV(active, tokens, false, nil) || !d.canAdmitKV(active, tokens, true, nil) {
		t.Fatal("admission did not distinguish an ordinary prompt from an active shared prefix")
	}
	p.appendPage(1, one)
	active = append(active, pagedKVReservation{seq: second, tokens: 32})
	if !d.canAdmitKV(active, tokens[:64], false, nil) {
		t.Fatal("an already shared active page was charged twice")
	}
}

func TestMetalPagedReleaseDropsPromptCheckpointWithoutRetainedKV(t *testing.T) {
	pool := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 4, extent: 4},
		stride: 4, pages: make([][]uint32, 1), tableHost: make([]float32, 4),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	pool.addPages(4)
	prompt := make([]int, metalKVPageTokens+1)
	d := &batchedMetalDecoder{
		paged: pool, model: &Decoder{qwen35: &qwen35Decoder{}},
		slots:    make([]*metalBatchSequence, 1),
		prefixes: []metalSlotPrefix{{prompt: prompt}},
	}
	seq := &metalBatchSequence{decoder: d, length: len(prompt)}
	d.slots[0] = seq
	for range 2 {
		pool.appendPage(0, d.takePagedPage())
	}

	// An interrupted request did not publish its consumed history, so its
	// slot has no retained KV even though it saved a recurrent checkpoint.
	seq.Release()
	if len(pool.pages[0]) != 0 {
		t.Fatal("released slot still owns pages")
	}
	next := d.NewSequenceForPrompt(append(slices.Clone(prompt), 1))
	if next == nil || next.Len() != 0 {
		t.Fatalf("reopened slot reused a checkpoint whose pages were released: %v", next)
	}
}

func TestPagedAdmissionUsesCandidateLoRA(t *testing.T) {
	base := []float32{0, 0}
	adapter := []float32{0.5, -1}
	for _, tc := range []struct {
		name                string
		resident, candidate []float32
		reuse, want         bool
	}{
		{"same mix", adapter, slices.Clone(adapter), true, true},
		{"default mix", adapter, nil, true, true},
		{"different scale", adapter, []float32{0.5, 1}, true, false},
		{"base to adapter", base, adapter, true, false},
		{"base to default", base, nil, true, false},
		{"adapter to base", adapter, base, true, false},
		{"explicit base", base, base, true, true},
		{"reuse disabled", adapter, adapter, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &metalPagedKV{
				layout: metalKVLayout{pages: 6, seed: 3, extent: 3},
				stride: 3, pages: make([][]uint32, 2), tableHost: make([]float32, 6),
				byHash:       make(map[metalKVHash]*metalCachedPage),
				growthPaused: func() bool { return true },
			}
			p.addPages(3)
			d := &batchedMetalDecoder{paged: p, model: &Decoder{}, lora: &metalLoRA{defaults: adapter}}
			seq := &metalBatchSequence{decoder: d, slot: 0, lora: tc.resident}
			prefix := make([]int, 2*metalKVPageTokens)
			for range 2 {
				p.appendPage(0, d.takePagedPage())
			}
			p.publishPrefix(seq, prefix)
			running := []*scheduledBatchRequest{{seq: seq, history: prefix, pos: len(prefix) - 1}}
			next := &scheduledBatchRequest{history: append(prefix, 1), reusePrompt: tc.reuse, lora: tc.candidate}
			var step batchIteration
			if got := step.admitKV(d, running, next); got != tc.want {
				t.Fatalf("admission = %t, want %t with one free page", got, tc.want)
			}
		})
	}
}

func TestMetalRetainPrefixProtectsPartialPage(t *testing.T) {
	for _, mode := range []string{"private", "shared", "published"} {
		t.Run(mode, func(t *testing.T) {
			p := &metalPagedKV{layout: metalKVLayout{pages: 4, seed: 4, extent: 4}, stride: 3, pages: make([][]uint32, 2), tableHost: make([]float32, 6), byHash: make(map[metalKVHash]*metalCachedPage)}
			p.addPages(4)
			d := &batchedMetalDecoder{paged: p, model: &Decoder{}, slots: make([]*metalBatchSequence, 2), prefixes: make([]metalSlotPrefix, 2)}
			seq := &metalBatchSequence{decoder: d, length: 96}
			d.slots[0] = seq
			d.prefixes[0].lora = "adapter"
			for range 3 {
				p.appendPage(0, d.takePagedPage())
			}
			tokens := make([]int, 96)
			for i := range tokens {
				tokens[i] = i
			}
			old := p.pages[0][1]
			switch mode {
			case "shared":
				p.appendPage(1, old)
			case "published":
				p.publishPrefix(seq, tokens)
			}
			want := 32
			if mode == "private" {
				want = 45
			}
			if got := seq.retainPrefix(45); got != want || seq.Len() != want || len(p.pages[0]) != metalKVPages(want) || d.prefixes[0].lora != "adapter" {
				t.Fatalf("retained %d, want %d, pages %v", got, want, p.pages[0])
			}
			if mode == "private" {
				return
			}
			p.appendPage(0, d.takePagedPage())
			if p.pages[0][1] == old {
				t.Fatal("append would overwrite another prefix")
			}
			if mode == "shared" {
				if p.refs[old] != 1 || p.pages[1][0] != old {
					t.Fatal("peer lost its original page")
				}
				return
			}
			updated := slices.Clone(tokens[:64])
			updated[45]++
			p.publishPrefix(seq, updated)
			if ids, _ := p.matchPrefix(updated, false, ""); len(ids) != 2 || ids[1] != p.pages[0][1] {
				t.Fatalf("new prefix not indexed: %v", ids)
			}
			if ids, _ := p.matchPrefix(tokens, false, ""); len(ids) != 3 || ids[1] != old {
				t.Fatalf("original prefix not preserved: %v", ids)
			}
		})
	}
}

// A hash-chain lookup stops at the first missing page. Evicting a parent
// before its children would strand the entire remaining cached suffix.
func TestMetalPagedPrefixEvictsTailFirst(t *testing.T) {
	const blocks = 4
	p := &metalPagedKV{
		layout: metalKVLayout{pages: blocks + 1, seed: blocks + 1, extent: blocks + 1},
		stride: blocks, pages: make([][]uint32, 2), tableHost: make([]float32, 2*blocks),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(blocks + 1)
	b := &batchedMetalDecoder{paged: p}
	input := make([]int, blocks*metalKVPageTokens)
	for i := range input {
		input[i] = i + 1
	}
	for range blocks {
		p.appendPage(0, b.takePagedPage())
	}
	p.publishPrefix(&metalBatchSequence{}, input)
	original := slices.Clone(p.pages[0])
	// A second request pins the root, and later releases it along with
	// an unrelated suffix. The older suffix should still go first.
	p.appendPage(1, original[0])
	p.appendPage(1, b.takePagedPage())
	branch := slices.Clone(input[:2*metalKVPageTokens])
	branch[metalKVPageTokens]++
	p.publishPrefix(&metalBatchSequence{slot: 1}, branch)
	p.trim(0, 0)
	if p.refs[original[0]] != 1 || p.idle.Len() != blocks-1 {
		t.Fatal("shared root became evictable")
	}
	p.trim(1, 0)
	for keep := blocks - 1; keep > 0; keep-- {
		if got := b.takePagedPage(); got != original[keep] {
			t.Fatalf("evicted page %d, want tail page %d", got, original[keep])
		}
		if pages, _ := p.matchPrefix(input, false, ""); !slices.Equal(pages, original[:keep]) {
			t.Fatalf("matched %v, want %v", pages, original[:keep])
		}
		if pages, _ := p.matchPrefix(branch, false, ""); len(pages) != 2 {
			t.Fatalf("newer branch lost pages: %v", pages)
		}
	}
	b.takePagedPage()
	if pages, _ := p.matchPrefix(branch, false, ""); !slices.Equal(pages, original[:1]) {
		t.Fatalf("wanted only the root after evicting the branch, got %v", pages)
	}
}

func TestMetalPagedPendingForkAdmission(t *testing.T) {
	const page = metalKVPageTokens
	// Two prompts need six pages separately, or four with two shared pages.
	p := &metalPagedKV{layout: metalKVLayout{pages: 6, seed: 4, extent: 2}, pages: make([][]uint32, 2),
		stride: 3, tableHost: make([]float32, 6), byHash: make(map[metalKVHash]*metalCachedPage),
		growthPaused: func() bool { return true }}
	p.addPages(4)
	d := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{}}, paged: p,
		slots: make([]*metalBatchSequence, 2), prefixes: make([]metalSlotPrefix, 2), lora: &metalLoRA{defaults: []float32{1}}}
	seq := &metalBatchSequence{decoder: d}
	d.slots[0] = seq
	history := make([]int, 2*page+3)
	for i := range history {
		history[i] = i + 1
	}
	source := &scheduledBatchRequest{seq: seq, history: history, reusePrompt: true}
	target := &scheduledBatchRequest{history: slices.Clone(history), reusePrompt: true, lora: []float32{1}}
	target.history[2*page]++
	var step batchIteration
	check := func(label string, want bool) {
		t.Helper()
		if got := step.admitKV(d, []*scheduledBatchRequest{source}, target); got != want {
			t.Fatalf("%s: admitted=%t, want %t", label, got, want)
		}
	}
	check("pending", true)
	target.history[2*page-1]++
	check("partial second page", false)
	target.history[2*page-1]--
	target.lora[0] = 0
	check("different adapter", false)
	target.lora[0] = 1
	source.reusePrompt = false
	check("source opted out", false)
	source.reusePrompt = true
	target.reusePrompt = false
	check("target opted out", false)
	target.reusePrompt = true
	source.mtp = true
	check("draft source", false)
	source.mtp = false
	target.mtp = true
	check("draft target", false)
	target.mtp = false
	// An idle slot can restore part of this prefix before the live fork.
	// Keep its private page in the budget until sharing actually occurs.
	d.prefixes[1] = metalSlotPrefix{live: target.history[:1], lora: seq.loraKey()}
	check("private partial page", false)
	d.prefixes[1] = metalSlotPrefix{}
	for range 2 {
		p.appendPage(0, d.takePagedPage())
	}
	seq.length, source.pos = 2*page, 2*page
	check("at boundary", true)
	p.appendPage(0, d.takePagedPage())
	seq.length++
	source.pos++
	check("past recurrent boundary", false)
	d.model.qwen35 = nil
	check("dense prefix still attachable", true)
}

func TestMetalPagedPendingForkReservesSamplingRow(t *testing.T) {
	p := &metalPagedKV{layout: metalKVLayout{pages: 2}, pages: make([][]uint32, 2)}
	p.addPages(2)
	d := &batchedMetalDecoder{paged: p, model: &Decoder{}}
	history := make([]int, 2*metalKVPageTokens)
	source := &scheduledBatchRequest{seq: &metalBatchSequence{decoder: d}, history: history, reusePrompt: true}
	target := &scheduledBatchRequest{history: history, reusePrompt: true}
	var step batchIteration
	if step.admitKV(d, []*scheduledBatchRequest{source}, target) {
		t.Fatal("counted the page containing the sampling token as shared")
	}
}

func TestMetalPagedPendingForkCountsEachPageOnce(t *testing.T) {
	const page = metalKVPageTokens
	// Two active requests already share one physical page and each
	// needs two more. The candidate must still pay for its private tail.
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 6, seed: 5, extent: 1}, stride: 3,
		pages: make([][]uint32, 3), tableHost: make([]float32, 9),
		byHash:       make(map[metalKVHash]*metalCachedPage),
		growthPaused: func() bool { return true },
	}
	p.addPages(5)
	d := &batchedMetalDecoder{paged: p, model: &Decoder{}}
	history := make([]int, 2*page+1)
	var running []*scheduledBatchRequest
	root := d.takePagedPage()
	for i := range 2 {
		s := &metalBatchSequence{decoder: d, slot: i, length: page}
		p.appendPage(i, root)
		p.publishPrefix(s, history[:page])
		branch := slices.Clone(history)
		branch[page] = i // Only the first leader shares the second page.
		running = append(running, &scheduledBatchRequest{seq: s, history: branch, pos: page, reusePrompt: true})
	}
	var step batchIteration
	target := &scheduledBatchRequest{history: history, reusePrompt: true}
	if step.admitKV(d, running, target) {
		t.Fatal("counted an already published page or multiple leaders twice")
	}
	p.addPages(1)
	if !step.admitKV(d, running, target) {
		t.Fatal("one new page should cover the private tail")
	}
}

func TestMetalPagedAdmissionNestedPendingForks(t *testing.T) {
	// All requests share two pages. Each pair shares one more, then
	// each request needs a private page for its last token.
	const page = metalKVPageTokens
	p := &metalPagedKV{layout: metalKVLayout{pages: 8}, pages: make([][]uint32, 4), growthPaused: func() bool { return true }}
	p.addPages(7)
	d := &batchedMetalDecoder{paged: p, model: &Decoder{qwen35: &qwen35Decoder{}}}
	requests := make([]*scheduledBatchRequest, 4)
	for i := range requests {
		history := make([]int, 3*page+1)
		history[2*page] = i / 2
		history[3*page] = i
		requests[i] = &scheduledBatchRequest{seq: &metalBatchSequence{decoder: d, slot: i}, history: history, reusePrompt: true}
	}
	var step batchIteration
	if !step.admitKV(d, requests[:2], requests[2]) {
		t.Fatal("charged both pending requests for their shared prefix")
	}
	if step.admitKV(d, requests[:3], requests[3]) {
		t.Fatal("admitted four private tails with only three pages left")
	}
	p.addPages(1)
	if !step.admitKV(d, requests[:3], requests[3]) {
		t.Fatal("did not account for both branches of the common prefix")
	}
	requests[1].reusePrompt = false
	if step.admitKV(d, requests[:3], requests[3]) {
		t.Fatal("discounted a private request")
	}
}

func TestMetalPagedAdmissionPrivateCandidate(t *testing.T) {
	// Two pending prompts can share two pages even when the third
	// request needs three private pages of its own.
	const page = metalKVPageTokens
	p := &metalPagedKV{layout: metalKVLayout{pages: 7}, pages: make([][]uint32, 3)}
	p.addPages(7)
	d := &batchedMetalDecoder{paged: p, model: &Decoder{}, lora: &metalLoRA{defaults: []float32{1}}}
	history := make([]int, 2*page+1)
	first := &metalBatchSequence{decoder: d}
	second := &metalBatchSequence{decoder: d, slot: 1}
	running := []*scheduledBatchRequest{
		{seq: first, history: history, reusePrompt: true},
		{seq: second, history: history, reusePrompt: true},
	}
	next := &scheduledBatchRequest{history: history}
	var step batchIteration
	if !step.admitKV(d, running, next) {
		t.Fatal("the candidate's cache policy disabled sharing between existing prompts")
	}
	second.lora = []float32{0}
	if step.admitKV(d, running, next) {
		t.Fatal("shared pages between different adapter mixes")
	}
	second.lora = nil
	p.pages[1] = []uint32{0}
	second.length = 1
	running[1].pos = 1
	if step.admitKV(d, running, next) {
		t.Fatal("discounted an attached private page")
	}
}

func TestMetalPrefixStateTransfer(t *testing.T) {
	// Reserve all but three snapshots. Give each kind of checkpoint one
	// buffer, then request them back in eviction order without allocating.
	d := &Decoder{qwen35: &qwen35Decoder{valueHeads: 1, keyHeads: 1, taps: 4}, blocks: []block{{dnet: &deltaNetBlock{}}}}
	size := d.qwen35StateFloats()
	allocated := 0
	d.ops.newZeroBuffer = func(n int) (buffer, error) {
		allocated++
		return &gptStorageBuffer{n: n}, nil
	}
	reserved := metalPrefixCheckpointBytes - 3*size*4
	b := &batchedMetalDecoder{model: d, paged: &metalPagedKV{}, prefixes: make([]metalSlotPrefix, 2), checkpointBytes: reserved}
	slot := b.allocatePrefixState()
	blockState := b.allocatePrefixState()
	page := &metalCachedPage{state: b.allocatePrefixState()}
	page.checkpoint = b.paged.states.PushBack(page)
	b.prefixes[0] = metalSlotPrefix{used: 2, prompt: []int{1}, promptMTP: true, state: slot}
	b.prefixes[1] = metalSlotPrefix{used: 1, blocks: []metalBlockCheckpoint{{length: 32, state: blockState}}}
	states := []growBuffer{blockState, slot, page.state}
	for i, want := range states {
		got := b.allocatePrefixState()
		if got != want || got.n != size || got.b.(*gptStorageBuffer).releases != 0 || allocated != 3 || b.checkpointBytes != metalPrefixCheckpointBytes {
			t.Fatalf("eviction %d: storage %+v, allocations %d, bytes %d", i, got, allocated, b.checkpointBytes)
		}
	}
	if p := b.prefixes[0]; p.state.b != nil || p.prompt != nil || p.promptMTP || len(b.prefixes[1].blocks) != 0 {
		t.Fatal("evicted slot still references a checkpoint")
	}
	if page.state.b != nil || page.checkpoint != nil || b.paged.states.Len() != 0 {
		t.Fatal("evicted page still references a checkpoint")
	}
	if b.allocatePrefixState().b != nil {
		t.Fatal("reused a snapshot still held by the caller")
	}
	for _, state := range states {
		b.releasePrefixState(state)
		if state.b.(*gptStorageBuffer).releases != 1 {
			t.Error("wrong release count")
		}
	}
	if b.checkpointBytes != reserved {
		t.Fatalf("checkpoint accounting changed by %d bytes", b.checkpointBytes-reserved)
	}
}

func TestAdmissionParkedPrefixConflicts(t *testing.T) {
	const page = metalKVPageTokens
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 3, seed: 3, extent: 3},
		stride: 2, pages: make([][]uint32, 3), tableHost: make([]float32, 6),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(3)
	b := &batchedMetalDecoder{
		paged: p, model: &Decoder{qwen35: &qwen35Decoder{}},
		slots: make([]*metalBatchSequence, 3), prefixes: make([]metalSlotPrefix, 3),
	}
	leader := &metalBatchSequence{decoder: b, length: page + 1}
	b.slots[0] = leader
	p.appendPage(0, b.takePagedPage())
	p.appendPage(0, b.takePagedPage())
	prompt := make([]int, page+1)
	entry := p.publishPrefix(leader, prompt[:page])
	b.prefixes[1].parked = metalPrefixDigest{length: page, key: entry.key}
	running := []pagedKVReservation{{seq: leader, tokens: page + 1}}
	if !b.canAdmitKV(running, prompt, true, nil) {
		t.Fatal("missed matching parked state")
	}
	// A disabled or unmet similarity threshold selects the empty LRU
	// slot. It cannot attach the other slot's parked recurrent state.
	b.prefixes[1].used = 1
	for _, threshold := range []float32{0, 1, .1} {
		b.slotSimilarity = &threshold
		if got := b.canAdmitKV(running, prompt, true, nil); got != (threshold == .1) {
			t.Fatalf("threshold %g: admission = %t", threshold, got)
		}
	}
	b.slotSimilarity = nil
	b.prefixes[1].lora = "other"
	if b.canAdmitKV(running, prompt, true, nil) {
		t.Fatal("credited a different adapter")
	}
	b.prefixes[1].lora = ""
	b.prefixes[2].live = prompt[:page]
	if b.canAdmitKV(running, prompt, true, nil) {
		t.Fatal("credited a shared page despite a competing private match")
	}
	// An earlier idle slot has the same common prefix, but its recurrent
	// state has advanced beyond it. Only the parked state can resume here.
	b.prefixes[1], b.prefixes[2] = b.prefixes[2], b.prefixes[1]
	b.prefixes[1].live = append(slices.Clone(prompt[:page]), 77)
	b.slotSimilarity = new(float32(.1))
	if slot, _ := b.preferredPromptSlot(prompt, page, ""); slot != 2 {
		t.Errorf("tied prefix chose slot %d, want the parked state in slot 2", slot)
	}
	if !b.canAdmitKV(running, prompt, true, nil) {
		t.Error("rejected a parked hit because of an idle slot that cannot win")
	}
	b.slotSimilarity = new(float32(page) / float32(len(prompt)))
	if slot, _ := b.preferredPromptSlot(prompt, page, ""); slot != 1 || b.canAdmitKV(running, prompt, true, nil) {
		t.Errorf("an equal-threshold tie overrode the LRU slot: %d", slot)
	}
	b.slotSimilarity = new(float32(.1))
	b.prefixes[1].live = prompt[:page]
	if slot, _ := b.preferredPromptSlot(prompt, page, ""); slot != 1 {
		t.Errorf("slot %d displaced a resumable live prefix", slot)
	}
	b.prefixes[1].live = prompt
	// A draft may reuse all tokens. The target needs the preceding
	// state to evaluate the final token and produce logits.
	if slot, _ := b.preferredPromptSlot(prompt, len(prompt), ""); slot != 1 {
		t.Errorf("slot %d displaced a complete draft match", slot)
	}
	if slot, _ := b.preferredPromptSlot(prompt, page, ""); slot != 2 || !b.canAdmitKV(running, prompt, true, nil) {
		t.Errorf("exact repeat missed the checkpoint for final-token replay: slot %d", slot)
	}
	// One more matching token is not useful when the recurrent state
	// already ran past it. Reuse the earlier complete page instead.
	longer := append(slices.Clone(prompt), 11)
	b.prefixes[1].live = append(slices.Clone(prompt), 12)
	if slot, _ := b.preferredPromptSlot(longer, len(longer)-1, ""); slot != 2 {
		t.Errorf("unusable longer history displaced the checkpoint: slot %d", slot)
	}
	if !b.canAdmitKV(running, longer, true, nil) {
		t.Error("admission missed the restorable page behind a longer history")
	}
	b.prefixes[1].prompt = prompt
	if slot, _ := b.preferredPromptSlot(longer, len(longer)-1, ""); slot != 1 {
		t.Errorf("ignored the longer saved prompt: slot %d", slot)
	}
	b.prefixes[1].prompt = nil
	b.slotSimilarity = new(float32(page) / float32(len(longer)))
	if slot, _ := b.preferredPromptSlot(longer, len(longer)-1, ""); slot != 1 || b.canAdmitKV(running, longer, true, nil) {
		t.Errorf("fallback ignored strict threshold: slot %d", slot)
	}
	b.slotSimilarity = new(float32(.1))
	b.prefixes[1].live = append(slices.Clone(prompt[:page]), 77)
	b.prefixes[2].parked.key[0] ^= 1
	if slot, _ := b.preferredPromptSlot(prompt, page, ""); slot != 1 {
		t.Errorf("slot %d won with a stale digest", slot)
	}
}

func TestBranchCopyProtectsMatchedIdlePages(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 2, seed: 2, extent: 2},
		stride: 2, pages: make([][]uint32, 1), tableHost: make([]float32, 2),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(2)
	b := &batchedMetalDecoder{paged: p}
	p.appendPage(0, b.takePagedPage())
	p.appendPage(0, b.takePagedPage())
	ids := make([]int, 2*metalKVPageTokens)
	p.publishPrefix(&metalBatchSequence{}, ids)
	p.trim(0, 0)
	p.matchPrefix(ids, true, "")
	if len(p.matched) != 2 || p.idle.Len() != 2 {
		t.Fatal("expected a full pool holding only the matched chain")
	}
	if _, ok := b.copyBranchPage(p.matched[0]); ok || p.idle.Len() != 2 || len(p.byHash) != 2 {
		t.Fatal("branch copy evicted its own prefix")
	}
}

func TestPeriodicCheckpointVictim(t *testing.T) {
	b := &batchedMetalDecoder{
		paged:    &metalPagedKV{},
		slots:    []*metalBatchSequence{nil, nil, {length: 128}},
		prefixes: []metalSlotPrefix{{live: make([]int, 256), used: 2}, {live: make([]int, 192), used: 1}, {}},
	}
	add := func(slot int, kind checkpointKind) *metalCachedPage {
		entry := &metalCachedPage{owner: slot, kind: kind, state: growBuffer{b: &gptStorageBuffer{n: 16}, n: 16}}
		entry.checkpoint = b.paged.states.PushBack(entry)
		return entry
	}
	early := add(2, periodicCheckpoint)
	idle := add(1, periodicCheckpoint)
	late := add(2, periodicCheckpoint)
	add(2, branchCheckpoint)
	add(1, promptCheckpoint)
	if got := b.recyclePeriodic(1); got.b != nil {
		t.Fatal("protected a stale history over the latest one")
	}
	for _, victim := range []*metalCachedPage{idle, late, early} {
		want := victim.state.b
		if got := b.recyclePeriodic(0); got.b != want || victim.checkpoint != nil || victim.state.b != nil {
			t.Fatal("wrong periodic checkpoint recycled")
		}
	}
	if got := b.recyclePeriodic(0); got.b != nil || b.paged.states.Len() != 2 {
		t.Fatal("recycled a branch or prompt endpoint")
	}
}

func TestMetalDuplicateSharedReplay(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	prefix := make([]int, metalKVPageTokens)
	first, duplicate := &gptStorageBuffer{n: 16}, &gptStorageBuffer{n: 16}
	for slot, buf := range []*gptStorageBuffer{first, duplicate} {
		p.appendPage(slot, b.takePagedPage())
		b.checkpointBytes += buf.n * 4
		b.publishReplay(&metalBatchSequence{decoder: b, slot: slot}, prefix, growBuffer{b: buf, n: buf.n}, promptCheckpoint)
	}
	_, entry := p.matchPrefix(prefix, true, "")
	if entry == nil || entry.owner != 0 || entry.state.b != first || entry.kind != promptCheckpoint || p.states.Len() != 1 {
		t.Fatalf("duplicate replaced the shared checkpoint: %+v", entry)
	}
	if b.checkpointBytes != first.n*4 || first.releases != 0 || duplicate.releases != 1 {
		t.Fatalf("checkpoint bytes %d, releases %d/%d", b.checkpointBytes, first.releases, duplicate.releases)
	}
}

func TestParkedSharedHeaderPriority(t *testing.T) {
	b := idleSlotCacheFixture()
	b.slotSimilarity = new(float32(.1))
	key := metalKVHash{3}
	page := &metalCachedPage{key: key, kind: sharedCheckpoint}
	b.paged.byHash[key] = page
	b.prefixes[0] = metalSlotPrefix{used: 1, parked: metalPrefixDigest{length: 352, key: key}}
	b.prefixes[1].used = 2
	check := func(want int) {
		t.Helper()
		if got, _ := b.preferredPromptSlot([]int{5}, 0, ""); got != want {
			t.Fatalf("selected slot %d, want %d", got, want)
		}
	}
	b.prefixes[0].parked.length = 256
	check(0)
	b.model.qwen35 = new(qwen35Decoder)
	check(1)
	b.model.nExperts = 256
	check(0)
	b.prefixes[0].parked.length = 352
	check(1)
	if b.sparePromptSlot(3, metalPrefixDigest{}) != 1 {
		t.Fatal("private snapshot would overwrite the header")
	}
	b.slotSimilarity = new(float32(0))
	check(0)
	b.slotSimilarity = new(float32(.1))
	page.state.b = &gptStorageBuffer{}
	check(0)
	page.state.b = nil
	delete(b.paged.byHash, key)
	check(0)
}

func TestHeaderParkingKeepsCurrentFork(t *testing.T) {
	b := idleSlotCacheFixture()
	b.prefixEpoch = 2
	b.prefixes[0] = metalSlotPrefix{used: 2, parked: metalPrefixDigest{length: metalBatchTile / 2, key: metalKVHash{1}}}
	b.slots[1] = new(metalBatchSequence)
	if slot := b.checkpointSlot(metalBatchTile); slot != -1 {
		t.Fatal("overwriting the first chunk of the same request")
	}
	b.prefixEpoch++
	if slot := b.checkpointSlot(metalBatchTile); slot != 0 {
		t.Fatal("old first chunk is no longer protected")
	}
}

func TestSharedHeaderRejectsIncompleteChain(t *testing.T) {
	b := idleSlotCacheFixture()
	entry := &metalCachedPage{key: metalKVHash{1}, parent: metalKVHash{2}}
	if b.parkSharedHeader(entry) {
		t.Fatal("missing parent accepted")
	}
	b.paged.byHash[entry.parent] = entry
	if b.parkSharedHeader(entry) {
		t.Fatal("unbounded chain accepted")
	}
}

func TestSharedHeaderRowsAcrossTiles(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	var page *metalCachedPage
	parent := p.rootHash
	for depth := 1; depth <= 64; depth++ {
		key := metalKVHash{byte(depth)}
		page = &metalCachedPage{key: key, parent: parent, kind: sharedCheckpoint}
		p.byHash[key] = page
		parent = key
		rows := depth * metalKVPageTokens
		if got := p.sharedHeaderRows(page); got != rows {
			t.Fatalf("depth %d: recovered %d rows, want %d", depth, got, rows)
		}
		b.prefixes[0].parked = metalPrefixDigest{length: rows, key: key}
		if got := b.parkedHeader(0); got != (rows > metalBatchTile/2) {
			t.Fatalf("header priority at %d rows: %t", rows, got)
		}
	}
	delete(p.byHash, metalKVHash{17})
	if got := p.sharedHeaderRows(page); got != 0 {
		t.Fatalf("broken chain reported %d rows", got)
	}
}

func TestRoutedLiveHeaderPolicy(t *testing.T) {
	d := &Decoder{qwen35: &qwen35Decoder{mlx4Experts: true}, nExperts: 256, blocks: []block{{moeBank: tailBank{grouped: true}}}}
	b := &batchedMetalDecoder{model: d}
	if !d.canShareHeaderState() {
		t.Fatal("missing grouped MLX4 support")
	}
	if b.retainHeaderRows(256) || !b.retainHeaderRows(512) {
		t.Fatal("changed the idle parking threshold")
	}
	d.blocks[0].moeBank = tailBank{}
	if d.canShareHeaderState() {
		t.Fatal("accepted ungrouped experts")
	}
	d.qwen35.mlx4Experts = false
	d.blocks[0].moeBank = tailBank{grouped: true}
	if d.canShareHeaderState() {
		t.Fatal("accepted a different routed format")
	}
}

// No slabs are needed to check the page table and eviction order.
// TestDenseForkFullPool also checks the copied data on Metal.
type forkPageRecorder struct {
	recorder
	err error
}

func (r forkPageRecorder) Finish() error { return r.err }
func (forkPageRecorder) Free()           {}

func TestPagedForkIdleVictim(t *testing.T) {
	for _, name := range []string{"full", "can-grow", "pressure", "checkpoint", "owns-tail", "copy-error"} {
		t.Run(name, func(t *testing.T) {
			p := &metalPagedKV{
				layout: metalKVLayout{pages: 3, seed: 3, extent: 3},
				stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
				byHash: make(map[metalKVHash]*metalCachedPage),
			}
			p.addPages(3)
			b := &batchedMetalDecoder{model: &Decoder{}, paged: p}
			src := &metalBatchSequence{decoder: b, slot: 0, length: 24}
			dst := &metalBatchSequence{decoder: b, slot: 1}
			b.slots = []*metalBatchSequence{src, dst}
			p.appendPage(0, b.takePagedPage())
			// Publish two independent idle prefixes, putting page 2
			// first in eviction order. Keep its actual match protected.
			first, second := b.takePagedPage(), b.takePagedPage()
			ids := make([]int, metalKVPageTokens)
			p.appendPage(1, second)
			p.publishPrefix(dst, ids)
			p.trim(1, 0)
			p.appendPage(1, first)
			other := slices.Clone(ids)
			other[0] = 1
			p.publishPrefix(&metalBatchSequence{slot: 1}, other)
			p.trim(1, 0)
			p.matchPrefix(ids, false, "")
			var copyErr error
			switch name {
			case "can-grow", "pressure":
				p.layout.pages++
				p.growthPaused = func() bool { return name == "pressure" }
			case "checkpoint":
				p.installCheckpoint(p.pageCache[first], 1, promptCheckpoint, growBuffer{b: &gptStorageBuffer{n: 16}, n: 16})
			case "owns-tail":
				p.appendPage(1, 2)
				dst.length = 1
			case "copy-error":
				copyErr = errors.New("failed blit")
			}
			b.model.ops.newRecorder = func() (recorder, error) { return forkPageRecorder{err: copyErr}, nil }
			forks := []promptPrefixFork{{source: src, target: dst, length: 16}}
			if err := b.sharePagedPrefixes(forks); err != nil {
				t.Fatal(err)
			}
			if p.pageCache[2] == nil || p.refs[0] != 1 || src.Len() != 24 {
				t.Fatal("lost protected page or active source")
			}
			if dst.Len() != forks[0].length {
				t.Fatalf("reported %d, committed %d", forks[0].length, dst.Len())
			}
			switch name {
			case "can-grow":
				if dst.Len() != 16 || !slices.Equal(p.pages[1], []uint32{3}) || len(p.byHash) != 2 || len(p.free) != 0 {
					t.Fatal("expected a private copy without evicting either cached page")
				}
			case "full":
				if dst.Len() != 16 || !slices.Equal(p.pages[1], []uint32{1}) || p.refs[1] != 1 || p.pageCache[1] != nil || len(p.free) != 0 {
					t.Fatal("expected a private copy in the unprotected idle page")
				}
			case "copy-error":
				if dst.Len() != 0 || len(p.pages[1]) != 0 || !slices.Equal(p.free, []uint32{1}) || p.refs[1] != 0 {
					t.Fatal("failed copy did not leave its destination free")
				}
			default:
				if dst.Len() >= 16 || len(p.byHash) != 2 || len(p.free) != 0 {
					t.Fatal("unexpected reuse or eviction")
				}
			}
		})
	}
}

// A boundary replay matches complete pages before the sampling token.
// The published page containing that token can itself lead the idle queue.
func TestPagedReplayProtectsIdleSource(t *testing.T) {
	for _, name := range []string{"full", "only-source", "can-grow", "pressure", "copy-error", "different-token"} {
		t.Run(name, func(t *testing.T) {
			p := &metalPagedKV{
				layout: metalKVLayout{pages: 3, seed: 3, extent: 3},
				stride: 2, pages: make([][]uint32, 1), tableHost: make([]float32, 2),
				byHash: make(map[metalKVHash]*metalCachedPage),
			}
			if name == "only-source" {
				p.layout.pages = 2
			}
			p.addPages(p.layout.pages)
			b := &batchedMetalDecoder{model: &Decoder{}, paged: p}
			p.appendPage(0, b.takePagedPage())
			p.appendPage(0, b.takePagedPage())
			ids := make([]int, 2*metalKVPageTokens)
			src := p.publishPrefix(&metalBatchSequence{}, ids)
			p.trim(0, 0)
			if name != "only-source" {
				p.appendPage(0, b.takePagedPage())
				other := make([]int, metalKVPageTokens)
				other[0] = 1
				p.publishPrefix(&metalBatchSequence{}, other)
				p.trim(0, 0)
			}
			if name == "can-grow" || name == "pressure" {
				p.layout.pages++
				p.growthPaused = func() bool { return name == "pressure" }
			}
			if name == "different-token" {
				ids[len(ids)-1]++
			}
			pages, boundary := p.matchPrefix(ids[:len(ids)-1], false, "")
			p.installPrefix(0, pages, metalKVPageTokens, 0)
			if p.idle.Front().Value != src || len(p.free) != 0 {
				t.Fatal("expected source at the front of a full pool")
			}
			b.model.ops.newRecorder = func() (recorder, error) {
				if name == "copy-error" {
					return nil, errors.New("no recorder")
				}
				return forkPageRecorder{}, nil
			}
			seq := &metalBatchSequence{decoder: b, length: metalKVPageTokens}
			b.attachPromptTail(seq, ids, seq.length, boundary, "")
			if p.byHash[src.key] != src || p.pageCache[src.page] != src || p.refs[src.page] != 0 || src.idle == nil {
				t.Fatal("evicted or modified replay source")
			}
			if name == "can-grow" {
				if seq.Len() != len(ids)-1 || !slices.Equal(p.pages[0], []uint32{0, 3}) || p.refs[3] != 1 || len(p.byHash) != 3 {
					t.Fatal("expected a fresh page without eviction")
				}
				return
			}
			if name == "full" {
				if seq.Len() != len(ids)-1 || !slices.Equal(p.pages[0], []uint32{0, 2}) || p.refs[2] != 1 || p.pageCache[2] != nil {
					t.Fatal("missing private replay copy")
				}
				return
			}
			if seq.Len() != metalKVPageTokens || len(p.pages[0]) != 1 {
				t.Fatal("credited an uncopied tail")
			}
			if name == "copy-error" {
				if !slices.Equal(p.free, []uint32{2}) {
					t.Fatal("lost destination on failure")
				}
			} else if len(p.byHash) != len(p.refs) {
				t.Fatal("unexpected eviction")
			}
		})
	}
}

// An edited prompt cannot use the exact replay digest. The idle slot
// must retain its match until it can copy the published tail.
func TestPagedEditedTailAtCapacity(t *testing.T) {
	const page = metalKVPageTokens
	for _, tc := range []struct {
		name string
		want int
	}{
		{"idle", 2*page - 4},
		{"growth", 2*page - 4},
		{"pressure", page},
		{"copy-error", page},
		{"slot-only", page},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := &metalPagedKV{
				layout: metalKVLayout{pages: 3, seed: 3, extent: 3},
				stride: 2, pages: make([][]uint32, 1), tableHost: make([]float32, 2),
				byHash: make(map[metalKVHash]*metalCachedPage),
			}
			p.addPages(3)
			ids := make([]int, 2*page)
			b := &batchedMetalDecoder{model: &Decoder{}, paged: p, slotOnly: tc.name == "slot-only",
				slots: make([]*metalBatchSequence, 1), prefixes: []metalSlotPrefix{{live: ids}}}
			other := make([]int, page)
			other[0] = 1
			p.appendPage(0, b.takePagedPage())
			idle := p.publishPrefix(&metalBatchSequence{}, other)
			p.trim(0, 0)
			p.appendPage(0, b.takePagedPage())
			p.appendPage(0, b.takePagedPage())
			src := p.publishPrefix(&metalBatchSequence{}, ids)
			if tc.name == "growth" || tc.name == "pressure" {
				p.layout.pages++
				p.growthPaused = func() bool { return tc.name == "pressure" }
			}
			b.model.ops.newRecorder = func() (recorder, error) {
				if tc.name == "copy-error" {
					return nil, errors.New("no recorder")
				}
				return forkPageRecorder{}, nil
			}
			branch := slices.Clone(ids)
			branch[2*page-4] = 2
			seq := b.NewSequenceForPrompt(branch)
			if seq == nil || seq.Len() != tc.want {
				t.Fatalf("expected %d cached rows", tc.want)
			}
			defer seq.Release()
			if p.byHash[src.key] != src || p.refs[src.page] != 0 || src.idle == nil {
				t.Fatal("original page no longer reusable")
			}
			if tc.name == "growth" && p.byHash[idle.key] != idle {
				t.Fatal("evicted before growing")
			}
			if tc.want > page && p.pages[0][1] == src.page {
				t.Fatal("writing into original page")
			}
		})
	}
}

// A displaced prompt can own a partial page or share a full page with
// its generated continuation. The two cases have different lifetimes.
func TestPagedDisplacedPromptTail(t *testing.T) {
	for _, name := range []string{"private", "sampled", "sampled-extend", "complete", "longer", "extend", "cross", "cross-full", "edit", "edit-full", "edit-boundary", "evict", "different-parent", "different-tail", "adapter", "slot-only", "short", "budget", "continue"} {
		t.Run(name, func(t *testing.T) {
			p := &metalPagedKV{
				layout: metalKVLayout{pages: 4, seed: 4, extent: 4, pageBytes: 1},
				stride: 4, pages: make([][]uint32, 2), tableHost: make([]float32, 8),
				byHash: make(map[metalKVHash]*metalCachedPage),
			}
			p.addPages(4)
			b := &batchedMetalDecoder{model: &Decoder{}, paged: p, slotOnly: name == "slot-only", slots: make([]*metalBatchSequence, 1)}
			b.model.ops.newRecorder = func() (recorder, error) { return forkPageRecorder{}, nil }
			ids := make([]int, 64)
			for i := range ids {
				ids[i] = 100 + i
			}
			n := 48
			switch name {
			case "short":
				n = 36
			case "adapter":
				n = 16 // no full pages to isolate the tail
			}
			s := b.NewSequenceForPrompt(ids[:n]).(*metalBatchSequence)
			p.appendPage(0, b.takePagedPage())
			tail := b.takePagedPage()
			p.appendPage(0, tail)
			s.length = n - 1
			if name == "sampled" || name == "sampled-extend" {
				s.length = n
			}
			s.RememberPrompt(ids[:s.length])
			key := s.promptTail.key
			s.length = n + 2
			if name == "complete" || name == "evict" || name == "cross-full" || name == "edit-full" {
				s.length = len(ids)
			}
			s.RememberConsumed(ids[:s.length])
			s.Release()
			if p.byHash[key] != nil {
				t.Fatal("indexed the prompt before displacement")
			}
			if name == "continue" {
				next := b.NewSequenceForPrompt(ids[:n+2])
				defer next.Release()
				if next.Len() != n+1 || p.pageCache[tail] != nil || p.pages[0][1] != tail {
					t.Fatal("sealed a continuing private page")
				}
				return
			}
			other := []int{7, 9}
			if name == "longer" {
				other = make([]int, 65)
				p.appendPage(1, b.takePagedPage())
				p.appendPage(1, b.takePagedPage())
				p.publishPrefix(&metalBatchSequence{slot: 1}, other[:64])
				p.trim(1, 0)
			}
			replacement := b.NewSequenceForPrompt(other)
			if name == "longer" && replacement.Len() != 64 {
				t.Fatal("failed to attach the longer chain")
			}
			replacement.Release()
			if name == "budget" || name == "evict" {
				b.trimPromptCache(0)
				if len(p.byHash) != 0 || len(p.byStart) != 0 || len(p.free) != 4 || p.idle.Len() != 0 {
					t.Fatal("eviction retained a key or a page")
				}
				return
			}
			query := slices.Clone(ids[:n])
			want := n - 1
			switch name {
			case "sampled-extend":
				want = n
				query = append(query, 8, 9)
			case "extend":
				query = append(query, 8, 9, 10, 11)
			case "cross", "cross-full":
				if name == "cross-full" {
					want = n // The published page also contains the sampling row.
				}
				query = append(query, make([]int, 40)...)
			case "different-parent":
				query[0]++
				want = 0
			case "edit", "edit-full":
				query[45]++
				want = 45
			case "edit-boundary":
				query[40]++
				want = 40
			case "different-tail":
				query[39]++
				want = 32
			case "adapter":
				b.lora = &metalLoRA{defaults: []float32{1}}
				want = 0
			case "slot-only":
				want = 0
			case "short":
				want = 32
			}
			// Admission may inspect the request repeatedly before taking
			// a slot. Preserve the previous match path and page ownership.
			// Exact sampled replays also look up the final input ID
			// during reservation. Admission only scans the prefix.
			if name != "sampled" {
				r := scheduledBatchRequest{history: query, reusePrompt: true}
				p.matched = []uint32{3}
				idle, free, entry := p.idle.Len(), len(p.free), p.byHash[key]
				for range 2 {
					if got := b.queuePrefix(&r); got != want {
						t.Fatalf("estimated %d rows, want %d", got, want)
					}
					if !slices.Equal(p.matched, []uint32{3}) || p.idle.Len() != idle || len(p.free) != free || p.byHash[key] != entry {
						t.Fatal("estimate changed the match path or cache")
					}
				}
			}
			next := b.NewSequenceForPrompt(query)
			defer next.Release()
			if next.Len() != want {
				t.Fatalf("restored %d rows, want %d", next.Len(), want)
			}
			switch name {
			case "private", "sampled", "sampled-extend", "longer", "extend", "cross", "edit", "edit-boundary":
				if p.pages[0][1] != tail || p.refs[tail] != 1 || p.byHash[key] != nil || p.pageCache[tail] != nil {
					t.Fatal("did not transfer private page")
				}
			case "complete", "cross-full", "edit-full":
				pages, _ := p.matchPrefix(ids, false, "")
				if len(pages) != 2 || pages[1] != tail || p.pages[0][1] == tail || p.byHash[key] == nil {
					t.Fatal("lost published continuation")
				}
			}
		})
	}
}

func TestDisplacedPrefixLongestMatch(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 4, extent: 4},
		stride: 2, pages: make([][]uint32, 1), tableHost: make([]float32, 2),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(4)
	b := &batchedMetalDecoder{model: &Decoder{}, paged: p, slots: make([]*metalBatchSequence, 1)}
	ids := make([]int, 48)
	for i := range ids {
		ids[i] = i + 1
	}
	for _, n := range []int{24, 12} {
		p.appendPage(0, b.takePagedPage())
		p.indexDisplacedTail(0, 0, &metalSlotPrefix{live: ids, promptTail: metalPrefixDigest{n, metalPrefixHash(p.rootHash, ids[:n])}})
		p.trim(0, 0)
	}
	for _, want := range []int{24, 12, 0} {
		seq := b.NewSequenceForPrompt(ids)
		if seq.Len() != want {
			t.Fatalf("restored %d rows, want %d", seq.Len(), want)
		}
		seq.Release()
	}
	if len(p.byHash) != 0 || len(p.free) != 4 {
		t.Fatal("stale hints retained pages")
	}
}

// A miss after eviction must stay bounded even for a long new prompt.
func BenchmarkDisplacedPrefixMiss(b *testing.B) {
	for _, tc := range []struct {
		name string
		mask uint32
	}{
		{"empty", 0},
		{"three", 1<<7 | 1<<15 | 1<<23},
		{"all", ^uint32(127)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			p := &metalPagedKV{tailRows: tc.mask, byHash: make(map[metalKVHash]*metalCachedPage)}
			for i := range 64 {
				p.byHash[metalKVHash{byte(i)}] = &metalCachedPage{}
			}
			d := &batchedMetalDecoder{model: &Decoder{}, paged: p}
			seq := &metalBatchSequence{decoder: d}
			prompt := make([]int, 1024)
			b.ReportAllocs()
			for b.Loop() {
				d.attachPromptTail(seq, prompt, 0, nil, "")
			}
		})
	}
}

func TestPagedEditSharedStart(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 2, seed: 2, extent: 2},
		stride: 1, pages: make([][]uint32, 1), tableHost: make([]float32, 1),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(2)
	b := &batchedMetalDecoder{model: &Decoder{}, paged: p}
	ids := make([]int, metalKVPageTokens)
	for i := range ids {
		ids[i] = i + 1
	}
	publish := func() *metalCachedPage {
		p.appendPage(0, b.takePagedPage())
		entry := p.publishPrefix(&metalBatchSequence{decoder: b}, ids)
		p.trim(0, 0)
		return entry
	}
	first := publish()
	ids[13]++
	second := publish()
	ids[27]++ // Mutating caller storage must not change the retained suffix.
	check := func() {
		t.Helper()
		if n, got := p.matchDisplacedTail(p.rootHash, ids, 0); n != 27 || got != second {
			t.Fatalf("matched %d rows from %p, want 27 from %p", n, got, second)
		}
		if _, got := p.matchDisplacedTail(p.rootHash, ids, 27); got != nil {
			t.Fatal("replaced an equally good live match")
		}
		if _, got := p.matchDisplacedTail(p.rootFor("adapter"), ids, 0); got != nil {
			t.Fatal("matched another adapter")
		}
	}
	check()
	b.evictIdlePage(first.idle)
	check()
	b.evictIdlePage(second.idle)
	if len(p.byStart) != 0 || len(p.byHash) != 0 {
		t.Fatal("retained evicted branches")
	}
}

func BenchmarkPagedEditIndex(b *testing.B) {
	var p metalPagedKV
	ids := make([]int, metalKVPageTokens)
	for i := range 256 {
		ids[0] = i
		p.indexPageStart(new(metalCachedPage), p.rootHash, ids)
	}
	b.Run("publish", func(b *testing.B) {
		var entry metalCachedPage
		b.ReportAllocs()
		for b.Loop() {
			p.indexPageStart(&entry, p.rootHash, ids)
		}
	})
	for _, tc := range []struct {
		name       string
		edit, want int
	}{{"miss", 0, 0}, {"match", 29, 29}} {
		b.Run(tc.name, func(b *testing.B) {
			tokens := slices.Clone(ids)
			tokens[tc.edit]++
			b.ReportAllocs()
			for b.Loop() {
				if n, _ := p.matchDisplacedTail(p.rootHash, tokens, 0); n != tc.want {
					b.Fatalf("matched %d rows, want %d", n, tc.want)
				}
			}
		})
	}
}

// Compare both sides of the binary search with an exhaustive scan as
// pages of different lengths enter and leave the same bucket.
func TestPagedEditBranchOrder(t *testing.T) {
	var p metalPagedKV
	rng := rand.New(rand.NewPCG(179, 1928))
	const count = 257
	ids := make([]int, metalKVPageTokens)
	key := metalPrefixHash(p.rootHash, ids[:pageStartRows])
	live := make(map[*metalCachedPage][]int)
	check := func(query []int) {
		t.Helper()
		common := func(a, b []int) int {
			i := 0
			for i < min(len(a), len(b)) && a[i] == b[i] {
				i++
			}
			return i
		}
		want := 0
		for _, branch := range live {
			want = max(want, common(query, branch))
		}
		n, entry := p.matchDisplacedTail(p.rootHash, query, 0)
		if n != want || entry == nil || common(query, live[entry]) != want {
			t.Fatalf("%d branches, query %v: got %d from %v, want %d", len(live), query, n, live[entry], want)
		}
	}
	entries := make([]metalCachedPage, count)
	for _, i := range rng.Perm(count) {
		ids[9], ids[11] = i%13, i
		branch := slices.Clone(ids[:12+rng.IntN(21)])
		live[&entries[i]] = branch
		p.indexPageStart(&entries[i], p.rootHash, branch)
	}
	for _, i := range rng.Perm(count) {
		query := slices.Clone(live[&entries[i]])
		check(query)
		at := pageStartRows + rng.IntN(len(query)-pageStartRows)
		query[at] += 1 - 2*rng.IntN(2)
		check(query)
		check(query[:at])
		p.removePageStart(&entries[i])
		delete(live, &entries[i])
		if len(p.byStart[key]) != len(live) {
			t.Fatal("eviction retained or lost a branch")
		}
		if len(live) > 0 {
			check(query)
		}
	}
	if len(p.byStart) != 0 {
		t.Fatal("empty bucket survived eviction")
	}
}

func BenchmarkPagedEditBranches(b *testing.B) {
	for _, count := range []int{1, 8, 64, 1024, 8192} {
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			var p metalPagedKV
			ids := make([]int, metalKVPageTokens)
			for i := range count {
				ids[pageStartRows] = i
				p.indexPageStart(new(metalCachedPage), p.rootHash, ids)
			}
			ids[29] = 1
			b.Run("lookup", func(b *testing.B) {
				b.ReportAllocs()
				i := 0
				for b.Loop() {
					ids[pageStartRows] = i % count
					if n, _ := p.matchDisplacedTail(p.rootHash, ids, 0); n != 29 {
						b.Fatal(n)
					}
					i++
				}
			})
			b.Run("insert-remove", func(b *testing.B) {
				b.ReportAllocs()
				ids[pageStartRows] = count / 2
				for b.Loop() {
					entry := new(metalCachedPage)
					p.indexPageStart(entry, p.rootHash, ids)
					p.removePageStart(entry)
				}
			})
		})
	}
}

// Concurrent prefill may write the same first page into two physical
// pages. Only the first owner appears in the complete-page index.
func TestPagedEditDuplicateParent(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 4, extent: 4},
		stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(4)
	b := &batchedMetalDecoder{model: &Decoder{}, paged: p, slots: make([]*metalBatchSequence, 2)}
	ids := make([]int, 56)
	for i := range ids {
		ids[i] = i + 1
	}
	first := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
	second := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
	for i, s := range []*metalBatchSequence{first, second} {
		p.appendPage(s.slot, b.takePagedPage())
		p.appendPage(s.slot, b.takePagedPage())
		ids[42] = 100 + i
		s.length = len(ids)
		s.RememberPrompt(ids)
		s.RememberConsumed(ids)
		s.Release()
	}
	for i := range b.prefixes {
		p.indexDisplacedTail(i, 0, &b.prefixes[i])
		p.trim(i, 0)
	}
	ids[53]++
	parent := metalPrefixHash(p.rootHash, ids[:metalKVPageTokens])
	for i := range 2 {
		ids[42] = 100 + i
		rows, entry := p.matchDisplacedTail(parent, ids[metalKVPageTokens:], 0)
		if rows != 21 || entry == nil {
			t.Fatalf("branch %d recovered %d rows, want 21", i, rows)
		}
	}
}

func TestMetalRootReplayReplacement(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	s := &metalBatchSequence{decoder: b, replayPrefix: true, maxSnapshots: 2}
	tokens := make([]int, 32)
	for _, n := range []int{8, 31, 8} {
		// The page can outlive its snapshot. Exercise both initial installation
		// and a later return to an existing page.
		key := metalPrefixHash(p.rootHash, tokens[:n])
		if p.byHash[key] == nil {
			p.byHash[key] = &metalCachedPage{key: key, parent: p.rootHash}
		}
		b.prefixes[0].prompt = tokens[:n]
		b.prefixes[0].state = growBuffer{b: &gptStorageBuffer{}, n: 1}
		b.checkpointBytes += 4
		b.rememberPagedCheckpoint(s, tokens[:n], promptCheckpoint)
		if got, entry := p.matchBranch(tokens, "", 0); got != n || entry != p.byHash[key] || p.states.Len() != 1 || b.checkpointBytes != 4 {
			t.Fatalf("replaced %d rows with %d, states=%d bytes=%d", n, got, p.states.Len(), b.checkpointBytes)
		}
		if _, entry := p.matchBranch(tokens, "adapter", 0); entry != nil {
			t.Fatal("crossed adapter namespace")
		}
		if _, entry := p.matchBranch(tokens, "", n); entry != nil {
			t.Fatal("replaced an equal match")
		}
		if _, entry := p.matchBranch(tokens[:n-1], "", 0); entry != nil {
			t.Fatal("restored a longer or stale branch")
		}
		tokens[n-1]++
		if _, entry := p.matchBranch(tokens, "", 0); entry != nil {
			t.Fatal("ignored final token")
		}
		tokens[n-1]--
	}
	b.releasePrefixState(p.takeCheckpoint(p.rootBranches[0]))
	if _, entry := p.matchBranch(tokens, "", 0); entry != nil || b.checkpointBytes != 0 {
		t.Fatal("evicted state still indexed or charged")
	}
}

func TestMetalRootReplayPair(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	s := &metalBatchSequence{decoder: b, replayPrefix: true}
	save := func(tokens []int) *metalCachedPage {
		t.Helper()
		key := metalPrefixHash(p.rootHash, tokens)
		entry := &metalCachedPage{key: key, parent: p.rootHash}
		p.byHash[key] = entry
		b.prefixes[0].prompt = tokens
		b.prefixes[0].state = growBuffer{b: &gptStorageBuffer{}, n: 1}
		b.checkpointBytes += 4
		b.rememberPagedCheckpoint(s, tokens, promptCheckpoint)
		return entry
	}
	tokens := make([]int, 31)
	long := save(tokens)
	short := save(tokens[:8])
	if n, e := p.matchBranch(tokens, "", 0); n != 31 || e != long {
		t.Fatal("more recent short header hid a longer match")
	}
	if n, e := p.matchBranch(tokens[:23], "", 0); n != 8 || e != short {
		t.Fatal("short fallback unavailable")
	}
	if p.rootBranches[0] != short {
		t.Fatal("lookup changed recency before attachment")
	}
	p.touchCheckpoint(long)
	other := slices.Clone(tokens)
	other[30] = 1
	peer := save(other)
	if short.state.b != nil || p.states.Len() != 2 || b.checkpointBytes != 8 {
		t.Fatal("did not recycle the least recently used snapshot")
	}
	for _, e := range []*metalCachedPage{long, peer} {
		if n, got := p.matchBranch(tokens, "", 0); n != 31 || got != e {
			t.Fatal("equal length headers aliased")
		}
		tokens[30]++
	}
	b.releasePrefixState(p.takeCheckpoint(peer))
	if p.rootBranches[0] != long || p.rootBranches[1] != nil {
		t.Fatal("eviction lost the other header")
	}
	b.releasePrefixState(p.takeCheckpoint(long))
	if p.rootBranches[0] != nil || b.checkpointBytes != 0 {
		t.Fatal("retained evicted snapshot")
	}
}

func TestParkedRootSelection(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{}
	threshold := float32(.1)
	b.slotSimilarity = &threshold
	p := b.paged
	const rows = metalKVPageTokens - 1
	ids := make([]int, rows+3)
	saved := metalPrefixDigest{length: rows, key: metalPrefixHash(p.rootHash, ids[:rows])}
	entry := &metalCachedPage{key: saved.key, rootRows: rows}
	entry.idle = p.idle.PushBack(entry)
	p.byHash[saved.key] = entry
	b.prefixes[0].parked = saved
	if got := b.selectPrefixSlot(ids, len(ids)-1, false, "", 0); got.slot != 0 || got.length != rows {
		t.Fatalf("missed parked header: %+v", got)
	}
	// An aligned exact replay must not consume the only short state.
	if got := b.selectPrefixSlot(ids, len(ids)-1, false, "", metalKVPageTokens); got.slot != 1 || !got.shared {
		t.Fatalf("overwrote shorter replay: %+v", got)
	}
	if p.matchesParkedPrompt(saved, ids[:rows-1], "") || p.matchesParkedPrompt(saved, ids, "adapter") {
		t.Fatal("matched incompatible prompt")
	}
	ids[rows-1]++
	if p.matchesParkedPrompt(saved, ids, "") {
		t.Fatal("ignored final token")
	}
	ids[rows-1]--
	p.free = nil
	if p.matchesParkedPrompt(saved, ids, "") {
		t.Fatal("selected read-only tail with no writable page")
	}
}
