package realfft

// Process adjacent columns together so the gather and scatter use
// contiguous pieces of each image row. The second buffer of each
// Stockham pass is shared by the four transforms.
func columns4[T float32 | float64](g Geometry, p *cpuAxis, temp []complex128, data []T, scale float64) fftPass {
	h, half := g.Height, g.Width/2+1
	groups := (half + 3) / 4
	return fftPass{g.Planes * groups, 4 * h, 5 * h, func(lo, hi int) {
		buf, slot := acquireWorker(5 * h)
		defer releaseWorker(buf, slot)
		work := (*buf)[:5*h]
		var block [4][]complex128
		spare := work[4*h:]
		for j := range block {
			block[j] = work[j*h : (j+1)*h]
		}
		for group := lo; group < hi; group++ {
			x := 4 * (group % groups)
			count := min(4, half-x)
			off := (group/groups)*h*half + x
			a, b, c, d := block[0], block[1], block[2], block[3]
			if count < 4 {
				for j := range count {
					for y := range h {
						k := off + y*half + j
						if g.Inverse {
							block[j][y] = complex(float64(data[2*k]), -float64(data[2*k+1]))
						} else {
							block[j][y] = temp[k]
						}
					}
					block[j], spare = p.forward(block[j], spare)
					for y, v := range block[j] {
						k := off + y*half + j
						if g.Inverse {
							temp[k] = v
						} else {
							data[2*k], data[2*k+1] = T(real(v)*scale), T(imag(v)*scale)
						}
					}
				}
				continue
			}
			stages := p.stages
			if stages[0].radix == 4 && startColumns(&block, temp, data, off, half, h, g.Inverse) ||
				stages[0].radix == 3 && startThreeColumns(&block, temp, data, off, half, h, g.Inverse) {
				stages = stages[1:]
			} else if g.Inverse {
				for y := range h {
					row := (*[8]T)(data[2*(off+y*half):])
					a[y] = complex(float64(row[0]), -float64(row[1]))
					b[y] = complex(float64(row[2]), -float64(row[3]))
					c[y] = complex(float64(row[4]), -float64(row[5]))
					d[y] = complex(float64(row[6]), -float64(row[7]))
				}
			} else {
				for y := range h {
					row := (*[4]complex128)(temp[off+y*half:])
					a[y], b[y], c[y], d[y] = row[0], row[1], row[2], row[3]
				}
			}
			for j := range block {
				block[j], spare = runStages(stages, block[j], spare)
			}
			a, b, c, d = block[0], block[1], block[2], block[3]
			if g.Inverse {
				if scatterInverse(temp[off:], &block, half, h) {
					continue
				}
				for y := range h {
					*(*[4]complex128)(temp[off+y*half:]) = [4]complex128{a[y], b[y], c[y], d[y]}
				}
			} else if !storeColumns(data[2*off:], &block, half, h, scale) {
				for y := range h {
					row := (*[8]T)(data[2*(off+y*half):])
					row[0], row[1] = T(real(a[y])*scale), T(imag(a[y])*scale)
					row[2], row[3] = T(real(b[y])*scale), T(imag(b[y])*scale)
					row[4], row[5] = T(real(c[y])*scale), T(imag(c[y])*scale)
					row[6], row[7] = T(real(d[y])*scale), T(imag(d[y])*scale)
				}
			}
		}
	}}
}
