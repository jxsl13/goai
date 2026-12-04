// Package blas supplies native CPU matrix products and float32 attention.
//
// # For the AI professional
//
// Build with cgo and the blas tag to register backend.BLAS on macOS
// (Accelerate) or Linux (OpenBLAS via pkg-config). Select it for a context
// with backend.Get and Context.WithBackend, or route OpMatMul or OpMHA with
// Context.WithOpBackend. Single-query float32 attention widens eligible row-major inputs
// to float64 and uses tiled DGEMM for its scores and weighted values. The
// softmax accumulates in float64 before each final float32 output store. Other layouts and exceptional
// values use the ordinary CPU attention kernel. The
// native library controls floating-point reduction order. Low bits can
// differ from the ordinary CPU backend. Large short-batch products on M2 Pro
// use concurrent GEMV calls bounded by GOMAXPROCS and the startup value of
// VECLIB_MAXIMUM_THREADS. On Linux, a pthread OpenBLAS build configured
// with OPENBLAS_NUM_THREADS=1 lets Go distribute independent attention
// heads across GOMAXPROCS workers. With multiple Go workers and an
// internally threaded BLAS, single-query attention uses the ordinary CPU implementation.
//
// On Apple Silicon with macOS 15 or newer, builds with GOEXPERIMENT=simd
// can also use float32 SGEMM for groups of at least
// 32 prompt queries. Query bands bound the score workspace. Causal attention
// aligns the last query with the last key. Window and ALiBi masks use ordinary
// attention. GOMAXPROCS and the startup value of VECLIB_MAXIMUM_THREADS
// bound concurrent prompt bands. Each worker uses thread-local single-threaded
// Accelerate calls. Linux uses ordinary Go attention for prompt queries.
//
// # For the newcomer
//
// In plain terms, this lets an application ask the computer's optimized math library to
// multiply matrices. Existing applications keep their usual backend selection.
//
// Further reading includes the BLAS Technical Forum standard for GEMM, GEMV
// and row-major transpose conventions.
// A QuantLlama decoder created with NewDecoder can retain a head-major,
// float64 copy of append-only float32 K/V rows when attention is routed
// here. Each layer and stream owns its packed history. DecodeStep with a
// public LlamaCache continues to read the supplied tensors on each call.
package blas
