//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux) && (!darwin || !arm64 || !goexperiment.simd || !amxhalf)

package cpuq8k

const useAMXHalfPrefill = false
