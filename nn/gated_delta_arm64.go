package nn

//go:noescape
func gatedDeltaStepNeon(memory, dst, query, key, value *float32, blocks, rows int, decay, beta float32)

func gatedDeltaStepVector(memory, dst, query, key, value []float32, decay, beta float32) int {
	rows := len(value) &^ 1
	if len(key)%16 != 0 || rows == 0 {
		return 0
	}
	gatedDeltaStepNeon(&memory[0], &dst[0], &query[0], &key[0], &value[0], len(key)/16, rows, decay, beta)
	return rows
}
