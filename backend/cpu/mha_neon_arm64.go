//go:build !goexperiment.simd

package cpu

//go:noescape
func mhaKeys4F32NEON(k, q *float32, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)

//go:noescape
func mhaValues4F32NEON(v, grad *float32, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)

//go:noescape
func mhaScoresF32NEON(q, k *float32, scores *float64, dk, stride, count int)

//go:noescape
func mhaWeightedValuesF32NEON(out, values *float32, weights *float64, dk, stride, count int)

//go:noescape
func mhaKeys4F64NEON(k, q *float64, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)

//go:noescape
func mhaValues4F64NEON(v, grad *float64, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)

//go:noescape
func mhaScoresF64NEON(q, k *float64, scores *float64, dk, stride, count int)

//go:noescape
func mhaWeightedValuesF64NEON(out, values *float64, weights *float64, dk, stride, count int, accumulate bool)

func mhaWeightedValuesF64(out, values *float64, weights *float64, dk, stride, count int) {
	mhaWeightedValuesF64NEON(out, values, weights, dk, stride, count, false)
}

var mhaF32NEON = mhaVectorKernels[float32]{
	keys: mhaKeys4F32NEON, values: mhaValues4F32NEON, scores: mhaScoresF32NEON,
	weightedValues: mhaWeightedValuesF32NEON, grouped: true,
}

var mhaF64NEON = mhaVectorKernels[float64]{
	keys: mhaKeys4F64NEON, values: mhaValues4F64NEON, scores: mhaScoresF64NEON,
	weightedValues: mhaWeightedValuesF64,
}

func init() {
	mhaF32Vector = &mhaF32NEON
	mhaF64Vector = &mhaF64NEON
}
