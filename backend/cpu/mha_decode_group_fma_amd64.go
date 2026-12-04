//go:build goexperiment.simd && amd64.v3

package cpu

func (x decodeVec) productAdd(y, acc decodeVec) decodeVec { return decodeVec{x.v.MulAdd(y.v, acc.v)} }
