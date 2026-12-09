// Package goai is a Go-native, full-spectrum AI library built Pure-Go-first /
// cgo-last. The project's intent, architecture decisions and verifiable
// contracts live in the .spectackle/ spec bundle; read them with
// `spectackle call get '{"id":"."}'` or the /spectackle-state command.
//
// Layer model:
//
//	L0   tensor                      tensor, dtype, device and views
//	L1   backend, backend/gpudecode  dispatch and resident execution contracts
//	     backend/ref                 reference kernels
//	L1b  backend/cpu, backend/blas, backend/cpuq8k, backend/metal,
//	     backend/cuda, backend/vulkan   concrete drivers
//	L2   autograd                    tape and gradient rules
//	L3   nn, ops, linalg             layers, eager operations and linear algebra
//	L4   nlp, nlp/gpu, vision, classic, rl   domain models and inference
//	L5   format                      model and tensor file formats
//
// Invariant: higher layers never import backend internals; every op has a
// Pure-Go fallback; CGO_ENABLED=0 builds green on macOS, Windows, Linux.
// These are contracts ARCH-011, ARCH-012 and ARCH-013 in the spec bundle.
package goai

// Version is the current library version. Pre-release: API unstable (§V8).
const Version = "0.0.0-dev"
