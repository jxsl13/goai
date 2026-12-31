package tokenlogprobs

// GradientBatch buffers up to four independent rows of stored exponentials.
// Each worker owns a batch. Call Flush before releasing the rows.
type GradientBatch[T float32 | float64] struct {
	rows [4]gradientRow[T]
	n    int
}

type gradientRow[T float32 | float64] struct {
	dst, src    []T
	peak        Peak[T]
	target      int
	cot, factor T
}

// Add accepts equal-width rows. Narrow rows use the scalar path.
func (b *GradientBatch[T]) Add(dst, src []T, peak Peak[T], target int, cot T, sum float64) {
	if len(dst) < 256 {
		Gradient(dst, src, peak, target, cot, sum)
		return
	}
	b.rows[b.n] = gradientRow[T]{dst, src, peak, target, cot, T(-float64(cot) / float64(T(sum)))}
	b.n++
	if b.n == len(b.rows) {
		b.four()
		b.n = 0
	}
}

// Flush finishes any incomplete batch in order.
func (b *GradientBatch[T]) Flush() {
	for i := range b.n {
		r := &b.rows[i]
		gradient(r.dst, r.src, r.peak, r.target, r.cot, r.factor)
	}
	b.n = 0
}

// Four separate recurrences avoid a dependency on the previous column
// of one row stalling the others. Split at target positions so all other
// columns need only a multiply, the signed-zero addition and subtraction.
func (b *GradientBatch[T]) four() {
	rx, ry, rz, rw := &b.rows[0], &b.rows[1], &b.rows[2], &b.rows[3]
	x, y, z, w := rx.dst, ry.dst, rz.dst, rw.dst
	ax, ay, az, aw := rx.factor, ry.factor, rz.factor, rw.factor
	tx, ty, tz, tw := rx.target, ry.target, rz.target, rw.target
	n := len(x)
	var sx, sy, sz, sw T
	for j := 0; j < n; {
		end := min(tx, ty, tz, tw)
		for ; j < end; j++ {
			vx := 0 + T(x[j]*ax)
			vy := 0 + T(y[j]*ay)
			vz := 0 + T(z[j]*az)
			vw := 0 + T(w[j]*aw)
			x[j], y[j], z[j], w[j] = vx, vy, vz, vw
			sx -= vx
			sy -= vy
			sz -= vz
			sw -= vw
		}
		if j == n {
			break
		}
		var gx, gy, gz, gw T
		if j == tx {
			gx += rx.cot
			tx = n
		}
		if j == ty {
			gy += ry.cot
			ty = n
		}
		if j == tz {
			gz += rz.cot
			tz = n
		}
		if j == tw {
			gw += rw.cot
			tw = n
		}
		x[j] = gx + T(x[j]*ax)
		y[j] = gy + T(y[j]*ay)
		z[j] = gz + T(z[j]*az)
		w[j] = gw + T(w[j]*aw)
		sx -= x[j]
		sy -= y[j]
		sz -= z[j]
		sw -= w[j]
		j++
	}
	correct(x, rx.src, rx.peak, sx)
	correct(y, ry.src, ry.peak, sy)
	correct(z, rz.src, rz.peak, sz)
	correct(w, rw.src, rw.peak, sw)
}
