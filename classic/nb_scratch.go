package classic

import "sync"

// Each scoring worker reuses one packing buffer across chunk claims.
// Packing overwrites every active lane, so a new chunk needs no clear.
type nbBuffer struct {
	pool   *sync.Pool
	packed []float64
}

var nbSmallPool, nbWidePool sync.Pool

func nbScratch(d int) *nbBuffer {
	pool, n := &nbSmallPool, nbTileFeatures
	if d > nbTileFeatures {
		pool, n = &nbWidePool, nbWideFeatures
	}
	if p, _ := pool.Get().(*nbBuffer); p != nil {
		return p
	}
	return &nbBuffer{pool, make([]float64, 16*n)}
}

func (p *nbBuffer) release() { p.pool.Put(p) }
