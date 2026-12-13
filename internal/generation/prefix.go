package generation

// SharedPrefix counts the equal leading token IDs in two sequences.
func SharedPrefix(a, b []int) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}
