package classic

import "sync"

// Fits release panels once the solver has finished using its kernel
// cache. Keep at most 1 MiB per pooled buffer. Always repack every lane.
const svcMaxPoolElements = 1 << 17

var svcPanelPool sync.Pool

func svcTrainingPanels(x [][]float64, d int) []float64 {
	packed := svcPanelBuffer(len(x) / 8 * 8 * d)
	svcPack(packed, x, d)
	return packed
}

func svcPanelBuffer(n int) []float64 {
	var packed []float64
	if n <= svcMaxPoolElements {
		if buf, ok := svcPanelPool.Get().(*[]float64); ok {
			packed = *buf
		}
	}
	return grownTo(packed, n)
}

func (kc *kernelCache) releasePanels() {
	packed := kc.packed
	kc.packed = nil
	if kc.smallRBF != nil {
		packed = kc.smallRBF.packed
		kc.smallRBF.packed = nil
	}
	releaseSVCBuffer(packed)
}

func releaseSVCBuffer(packed []float64) {
	if packed != nil && cap(packed) <= svcMaxPoolElements {
		clear(packed)
		buf := packed
		svcPanelPool.Put(&buf)
	}
}

// Pack only complete groups. Partial groups retain the ordered Go loop.
func svcPack(dst []float64, rows [][]float64, d int) {
	for i := 0; i+8 <= len(rows); i += 8 {
		if svcVectorRows && d >= 8 && d <= svcMaxQueryWidth {
			svcPack8(dst, rows[i:i+8], d)
			dst = dst[8*d:]
			continue
		}
		for lane, row := range rows[i : i+8] {
			for j, v := range row[:d] {
				dst[j*8+lane] = v
			}
		}
		dst = dst[8*d:]
	}
}

// An arbitrary training band may begin or end inside an eight-row panel.
// Keep the original bounds for the exponential pass after this reduction.
func svcProducts(dst, query []float64, rows [][]float64, packed []float64, offset int, rbf bool) {
	if len(packed) > 0 && len(dst) >= 8 {
		start := (-offset) & 7
		end := start + (len(dst)-start)/8*8
		if end > start {
			if start > 0 {
				svcPlainProducts(dst[:start], query, rows[:start], rbf)
			}
			d := len(query)
			svcPanelKernel(dst[start:end], query, packed[(offset+start)*d:(offset+end)*d], rbf)
			dst, rows = dst[end:], rows[end:]
		}
	}
	if len(dst) > 0 {
		svcPlainProducts(dst, query, rows, rbf)
	}
}

func svcPlainProducts(dst, query []float64, rows [][]float64, rbf bool) {
	if rbf {
		rbfDistanceBand(dst, query, rows)
	} else {
		dotColumnBand(dst, query, rows)
	}
}
