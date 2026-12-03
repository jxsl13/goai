// Package blas supplies native float32 and float64 CPU matrix multiplication.
//
// # For the AI professional
//
// Build with cgo and the blas tag to register backend.BLAS on macOS
// (Accelerate) or Linux (OpenBLAS via pkg-config). Select it for a context
// with backend.Get and Context.WithBackend or route just OpMatMul with
// Context.WithOpBackend. Other operators use the usual CPU fallback. The
// native library controls its worker threads and floating-point reduction
// order. Low bits can differ from the ordinary CPU backend.
//
// # For the newcomer
//
// In plain terms, this lets an application ask the computer's optimized math library to
// multiply matrices. Existing applications keep their usual backend selection.
//
// Further reading: the BLAS Technical Forum standard for the GEMM and GEMV
// operations and row-major transpose conventions.
package blas
