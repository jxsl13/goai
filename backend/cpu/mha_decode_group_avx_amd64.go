//go:build goexperiment.simd && !amd64.v3

package cpu

// GOAMD64 v1 and v2 scalar multiply-add expressions round the product
// before adding it. Preserve that policy for weighted values.
func (x decodeVec) productAdd(y, acc decodeVec) decodeVec { return decodeVec{x.v.Mul(y.v).Add(acc.v)} }
