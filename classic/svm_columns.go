package classic

// Supply kernel columns lazily. At most 32 idle 256 KiB slabs survive
// across fits, independently of worker count. Never share a live slab.
const svcSlabSize = 1 << 15

type svcSlab [svcSlabSize]float64

var svcIdleColumns = make(chan *svcSlab, 32)

type svcColumns struct {
	slabs []*svcSlab
	free  []float64
}

func (s *svcColumns) alloc(n int) []float64 {
	if n < 128 || n > svcSlabSize/4 {
		return make([]float64, n)
	}
	if len(s.free) < n {
		// Keep unused slab tails bounded even on very large or long
		// fits. Further columns follow the existing FIFO allocation path.
		if len(s.slabs) >= cap(svcIdleColumns) {
			return make([]float64, n)
		}
		var slab *svcSlab
		select {
		case slab = <-svcIdleColumns:
		default:
			slab = new(svcSlab)
		}
		s.slabs = append(s.slabs, slab)
		s.free = slab[:]
	}
	col := s.free[:n:n]
	s.free = s.free[n:]
	return col
}

func (s *svcColumns) release() {
	for _, slab := range s.slabs {
		if len(svcIdleColumns) == cap(svcIdleColumns) {
			break
		}
		clear(slab[:])
		select {
		case svcIdleColumns <- slab:
		default:
		}
	}
	*s = svcColumns{}
}
