//go:build cgo && (arm64 || amd64) && (darwin || linux) && (!darwin || !arm64)

package cpuq8k

const useAMXHalfPrefill = false

func amxHalfPrefillEligible(m, n, k int) bool { return false }
