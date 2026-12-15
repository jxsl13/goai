//go:build darwin && arm64 && cgo

package cpuactivation

/*
#cgo CFLAGS: -O3
int goai_qwen_conv4(float *out, const float *input, const float *weights,
                   const float *history, int width, int n);
int goai_qwen_apply_gate(float *out, const float *gate, int n);
int goai_swiglu_f64(float *gate, const float *up, int n);
*/
import "C"

// Conv4SiLUPrefix writes the vectorized prefix of the four-tap channel range [first,last) and returns the number of channels processed.
func Conv4SiLUPrefix(out, input, weights, history []float32, width, first, last int) int {
	count := (last - first) &^ 3
	if count == 0 {
		return 0
	}
	return int(C.goai_qwen_conv4((*C.float)(&out[first]), (*C.float)(&input[first]),
		(*C.float)(&weights[4*first]), (*C.float)(&history[first]), C.int(width), C.int(count)))
}

// MultiplySiLUPrefix multiplies the output prefix by float32 SiLU values and returns the number of elements processed.
func MultiplySiLUPrefix(out, gate []float32) int {
	count := len(out) &^ 3
	if count == 0 {
		return 0
	}
	return int(C.goai_qwen_apply_gate((*C.float)(&out[0]), (*C.float)(&gate[0]), C.int(count)))
}

// FuseSwiGLU applies the float64 SiLU reference followed by a float32
// multiplication. The caller supplies equal lengths divisible by four.
func FuseSwiGLU(gate, up []float32) bool {
	return C.goai_swiglu_f64((*C.float)(&gate[0]), (*C.float)(&up[0]), C.int(len(gate))) != 0
}
