package generation

import "slices"

// Lookup returns the continuation position and length of the longest
// recurring suffix. A zero length means there was no match.
func Lookup(history []int, maximum int) (from, length int) {
	n := len(history)
	maximum = min(maximum, n-1)
	if maximum < 1 {
		return 0, 0
	}
	// A repeated prefix is already the earliest possible full match.
	// This also avoids repeatedly extending overlapping runs of one token.
	if slices.Equal(history[:maximum], history[n-maximum:]) {
		return maximum, maximum
	}
	return LookupIn(history, history, maximum)
}

// LookupIn is [Lookup] in another text. It finds the longest suffix of
// history that text contains with at least one token after it.
func LookupIn(text, history []int, maximum int) (from, length int) {
	n := len(history)
	maximum = min(maximum, n)
	if maximum < 1 {
		return 0, 0
	}
	// Every matching suffix ends in the same token. Scan candidate ends
	// once, extending backwards only on a hit. Equal lengths keep the
	// earliest match, including occurrences overlapping the suffix.
	last := history[n-1]
	for end := 1; end < len(text); end++ {
		if text[end-1] != last {
			continue
		}
		size := 1
		for size < min(end, maximum) && text[end-1-size] == history[n-1-size] {
			size++
		}
		if size > length {
			length, from = size, end
			if length == maximum {
				break
			}
		}
	}
	return from, length
}
