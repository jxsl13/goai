package gpu

import (
	"slices"
	"testing"
)

func TestMetalPagedPrefixLRU(t *testing.T) {
	pool := &metalPagedKV{
		maxPages: 3, stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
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
