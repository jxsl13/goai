//go:build !goexperiment.simd

package cpu

//go:noescape
func mhaKeys4F32NEON(k, q *float32, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)

//go:noescape
func mhaValues4F32NEON(v, grad *float32, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)

//go:noescape
func mhaScoresF32NEON(q, k *float32, scores *float64, dk, stride, count int)

var mhaBackwardF32NEON = mhaBackwardF32Kernels{
	keys:   mhaKeys4F32NEON,
	values: mhaValues4F32NEON,
	scores: mhaScoresF32NEON,
}

func init() { mhaBackwardF32Vector = &mhaBackwardF32NEON }
