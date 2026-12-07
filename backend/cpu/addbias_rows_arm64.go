package cpu

//go:noescape
func addBiasRowsF64NEON(dst, x, bias *float64, rows, cols int)

//go:noescape
func addBiasRowsF32NEON(dst, x, bias *float32, rows, cols int)

func init() {
	addBiasRowsF64 = addBiasRowsF64NEON
	addBiasRowsF32 = addBiasRowsF32NEON
}
