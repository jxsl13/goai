package classic

import (
	"math"

	"github.com/jxsl13/goai/internal/parallel"
)

// A compressed row also contains the intercept, always last. Keeping the
// entries sorted preserves feature order in logits and the upper triangle
// of each weighted Gram block.
type softmaxEntry struct {
	index int
	value float64
}
type softmaxSparse [][]softmaxEntry

func compressSoftmax(x [][]float64, d int) softmaxSparse {
	n := len(x)
	if d < 32 || n < 64 {
		return nil
	}
	// Avoid allocating scratch on ordinary dense inputs.
	used := 0
	for _, row := range x[:8] {
		for _, v := range row {
			if v != 0 {
				used++
			}
		}
	}
	if used > 4*d {
		return nil
	}
	if d >= 96 && d <= binaryMaxFeatures && used <= 8*32 {
		if rows := indexedSoftmax(x, d); rows != nil {
			return rows
		}
	}
	// Keep the workers on disjoint rows for both passes. A negative
	// count requests dense handling of NaNs and infinities.
	offsets := make([]int, n+1)
	split := func(f func(int, int)) {
		if n*d >= 1<<17 {
			parallel.Rows(n, f)
		} else {
			f(0, n)
		}
	}
	split(func(lo, hi int) {
		for i := lo; i < hi; i++ {
			count := 1
			for _, v := range x[i] {
				if v != 0 {
					if !(math.Abs(v) < math.Inf(1)) {
						count = -1
						break
					}
					count++
				}
			}
			offsets[i+1] = count
		}
	})
	// A few dense rows can dominate the quadratic Gram work even if
	// average occupancy is low. Include the intercept in the estimate.
	var cost int64
	for i := range n {
		count := offsets[i+1]
		if count < 0 {
			return nil
		}
		cost += int64(count) * int64(count)
		offsets[i+1] += offsets[i]
	}
	if offsets[n] > n*d/5 || cost > int64(n*d)*int64(d)/10 {
		return nil
	}
	rows := make(softmaxSparse, n)
	data := make([]softmaxEntry, offsets[n])
	split(func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r := data[offsets[i]:offsets[i]:offsets[i+1]]
			for j, v := range x[i] {
				if v != 0 {
					r = append(r, softmaxEntry{j, v})
				}
			}
			rows[i] = append(r, softmaxEntry{d, 1})
		}
	})
	return rows
}

// Keep the nonzero positions found by the count pass so the second
// pass reads only active features. Wider rows use the ordinary packer.
func indexedSoftmax(x [][]float64, d int) softmaxSparse {
	n := len(x)
	buf := olsIndexPool.Get().(*[]olsRow)
	if cap(*buf) < n {
		*buf = make([]olsRow, n)
	}
	if cap(*buf) <= 16384 {
		defer olsIndexPool.Put(buf)
	}
	idx := (*buf)[:n]
	scan := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			idx[i].scan(x[i], 0)
		}
	}
	if n*d >= 1<<17 {
		parallel.Rows(n, scan)
	} else {
		scan(0, n)
	}
	total := n
	var cost int64
	for i := range idx {
		count := idx[i].count
		if count < 0 {
			return nil
		}
		total += count
		cost += int64((count + 1) * (count + 1))
	}
	if total > n*d/5 || cost > int64(n*d)*int64(d)/10 {
		return nil
	}
	data := make([]softmaxEntry, 0, total)
	rows := make(softmaxSparse, n)
	for i, row := range x {
		start := len(data)
		for _, j := range idx[i].cols[:idx[i].count] {
			data = append(data, softmaxEntry{int(j), row[j]})
		}
		data = append(data, softmaxEntry{d, 1})
		rows[i] = data[start:len(data):len(data)]
	}
	return rows
}

func (s softmaxSparse) logits(dst, theta []float64, i int) {
	switch len(dst) {
	case 1:
		var a float64
		for _, v := range s[i] {
			a += v.value * theta[v.index]
		}
		dst[0] = a
		return
	case 2:
		var a, b float64
		for _, v := range s[i] {
			w := theta[2*v.index:][:2]
			a += v.value * w[0]
			b += v.value * w[1]
		}
		dst[0], dst[1] = a, b
		return
	}
	clear(dst)
	for _, v := range s[i] {
		w := theta[v.index*len(dst):][:len(dst)]
		for c := range dst {
			dst[c] += v.value * w[c]
		}
	}
}

func (s softmaxSparse) gradient(sums, probs []float64, y []int, k, c int) {
	clear(sums)
	for i, row := range s {
		g := probs[i*k+c]
		if y[i] == c {
			g--
		}
		for _, v := range row {
			sums[v.index] += g * v.value
		}
	}
}

func (s softmaxSparse) gram(block []float64, offsets []int, probs []float64, k, first, last, c, j int) {
	for i, row := range s {
		pr := probs[i*k:][:k]
		w := -pr[c] * pr[j]
		if c == j {
			w += pr[c]
		}
		for p, a := range row {
			if a.index < first {
				continue
			}
			if a.index >= last {
				break
			}
			wa := w * a.value
			base := offsets[a.index] - (a.index &^ 3)
			for _, b := range row[p : len(row)-1] {
				block[base+b.index] += wa * b.value
			}
			// The intercept follows the stored feature span. A full
			// triangle may have extra alignment padding after it.
			block[min(base+len(offsets)-2, offsets[a.index+1]-1)] += wa * row[len(row)-1].value
		}
	}
}
