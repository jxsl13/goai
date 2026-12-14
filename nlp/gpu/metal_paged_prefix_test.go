package gpu

import (
	"errors"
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
	matched, _ := pool.matchPrefix(input, false)
	if !slices.Equal(matched, []uint32{first, second}) || pool.idle.Len() != 2 {
		t.Fatal("released pages were not indexed in order")
	}
	altered := slices.Clone(input)
	altered[0] += 19
	if matched, _ := pool.matchPrefix(altered, false); len(matched) != 0 {
		t.Fatal("a different parent block matched")
	}
	pool.appendPage(1, first)
	pool.trim(1, 0)
	fresh := decoder.takePagedPage()
	if fresh == first || fresh == second || decoder.takePagedPage() != second {
		t.Fatal("allocation must use a blank page before the least-recently-used cached page")
	}
	matched, _ = pool.matchPrefix(input, false)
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
				alloc: func(int) (buffer, error) {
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
