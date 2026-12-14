package gpudecode

// Operation selectors passed to [Recorder.Unary].
const (
	// UnarySiLU computes x * sigmoid(x).
	UnarySiLU = 6
	// UnaryGELU computes the Gaussian error linear unit.
	UnaryGELU = 9
	// UnaryReLU2 squares max(x, 0).
	UnaryReLU2 = 10
	// UnarySigmoid computes 1 / (1 + exp(-x)).
	UnarySigmoid = 11
	// UnarySoftplus computes log(1 + exp(x)).
	UnarySoftplus = 12
	// UnaryReLU computes max(x, 0).
	UnaryReLU = 13
)

// Operation selectors passed to [Recorder.Binary].
const (
	// BinaryAdd computes a + b.
	BinaryAdd = 0
	// BinaryMul computes a * b.
	BinaryMul = 2
	// BinarySwiGLU computes SiLU(a) * b.
	BinarySwiGLU = 6
	// BinaryGeGLUTanh computes tanh-approximated GELU(a) * b.
	BinaryGeGLUTanh = 7
)
