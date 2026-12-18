package hwprobe

import "math"

// vmPages holds host virtual memory page counts. Anonymous pages include
// purgeable ones; file-backed pages are the file cache, including mapped
// model weights.
type vmPages struct {
	pageSize                                 uint64
	free, inactive, purgeable, speculative   uint64
	wired, compressor, anonymous, fileBacked uint64
}

// reclaimableBytes returns the memory a new process can use without paging
// out other applications. It is the larger of two lower bounds:
//
//   - free, inactive and purgeable pages;
//   - physical memory minus wired pages, compressed pages and application
//     memory (anonymous pages that are not purgeable).
//
// The second bound counts the file cache, which the OS evicts on demand.
// Without it a host that has just read a model file, or another one, reports
// that memory as taken although loading the model reuses or evicts it.
func reclaimableBytes(physical uint64, p vmPages) (int64, bool) {
	if p.pageSize == 0 || physical > math.MaxInt64 {
		return 0, false
	}
	limit := physical / p.pageSize
	ready := sumPages(limit, p.free, p.inactive, p.purgeable)
	app := p.anonymous - min(p.anonymous, p.purgeable)
	held := sumPages(limit, p.wired, p.compressor, app)
	return int64(max(ready, limit-held) * p.pageSize), true
}

// sumPages adds page counts, saturating at limit.
func sumPages(limit uint64, counts ...uint64) uint64 {
	var total uint64
	for _, n := range counts {
		total += min(n, limit-total)
	}
	return total
}
