//go:build !purego && !race

package rl

//go:noescape
func gae8(adv, ret, r, v *float64, d *bool, envs, count int, gamma, decay float64)

//go:noescape
func discount8(dst, r *float64, envs, count int, gamma float64)

// Bound uninterrupted assembly work and pass pointers to the last group.
func gaePrefix(a, b, r, v []float64, d []bool, envs, end int, gamma, decay float64) int {
	for end >= 8 {
		count := min(end&^7, 32768)
		i := end - 8
		gae8(&a[i], &b[i], &r[i], &v[i], &d[i], envs, count, gamma, decay)
		end -= count
	}
	return end
}

func discountPrefix(dst, r []float64, envs, end int, gamma float64) int {
	for end >= 8 {
		count := min(end&^7, 32768)
		i := end - 8
		discount8(&dst[i], &r[i], envs, count, gamma)
		end -= count
	}
	return end
}
