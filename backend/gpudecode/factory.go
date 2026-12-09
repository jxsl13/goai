package gpudecode

import "github.com/jxsl13/goai/backend"

// RecorderFactory supplies resident storage and command recorders for model inference.
// A factory may additionally implement SupportsPackedSwiGLU() bool to advertise packed gate/up execution.
type RecorderFactory interface {
	// Name identifies this driver in the backend registry.
	Name() backend.Name
	NewDecodeBuffer(data []float32) (Buffer, error)
	NewDecodeRecorder() (Recorder, error)
	UploadDecodeWeight(weight []byte, qt uint32, n, k int) (Weight, error)
}

// MetalFactory adds the optional storage, recording and profiling facilities used by Metal decoders.
type MetalFactory interface {
	RecorderFactory
	NewDecodeRecorderPool() func(concurrent bool) (Recorder, error)
	NewDecodeF16KVBuffer(n int) (Buffer, error)
	GroupDecodeWeights(weights []Weight) (Weight, error)
	SupportsPackedSwiGLU() bool
	NewDecodeProfilingRecorder(maxEvents int, dst *backend.RecorderProfile) (Recorder, error)
}
