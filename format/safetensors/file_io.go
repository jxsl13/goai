package safetensors

import (
	"fmt"
	"os"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

const readGrain = 1 << 20

func parallelRead(size int64) bool {
	return size >= 2*readGrain && parallel.Workers() > 1 && runtime.GOMAXPROCS(0) > 1
}

type fileRange struct {
	name string
	data []byte
	off  int64
}

// Read adjacent ranges into disjoint destinations. The data in a
// single tensor can also span workers, without a second payload buffer.
func readRanges(f *os.File, ranges []fileRange) error {
	var once sync.Once
	var first error
	parallel.Rows(len(ranges), func(lo, hi int) {
		for _, r := range ranges[lo:hi] {
			if _, err := f.ReadAt(r.data, r.off); err != nil {
				once.Do(func() { first = fmt.Errorf("safetensors: tensor %q: read data: %w", r.name, err) })
				return
			}
		}
	})
	return first
}

// Split a large tensor into at most one range per worker. Small tensors
// can share a batch, so their reads need only one worker dispatch.
func appendRanges(batch []fileRange, name string, data []byte, off int64) []fileRange {
	if len(data) == 0 {
		return batch
	}
	parts := min(max(1, len(data)/readGrain), parallel.Workers(), runtime.GOMAXPROCS(0))
	chunk := 1 + (len(data)-1)/parts
	for len(data) > 0 {
		n := min(chunk, len(data))
		batch = append(batch, fileRange{name, data[:n:n], off})
		data = data[n:]
		off += int64(n)
	}
	return batch
}
