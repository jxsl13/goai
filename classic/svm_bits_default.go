//go:build !goexperiment.simd || (!arm64 && !amd64)

package classic

const svcVectorExp = false
