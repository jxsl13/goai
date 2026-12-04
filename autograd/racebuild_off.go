//go:build !race

package autograd

// raceBuild reports whether this binary was built with the race detector.
//
// Race instrumentation can change floating-point contraction on arm64.
// Tests comparing frozen bits need a reference from the same build mode.
// Serial/parallel equivalence checks run both sides in the same binary.
const raceBuild = false
