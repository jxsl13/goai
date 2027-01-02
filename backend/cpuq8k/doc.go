// Package cpuq8k supplies a native CPU backend for Q4_K and Q6_K
// projections with block-quantized activations. On supported CPUs it packs
// groups of four output rows and uses NEON or AVX2 to quantize activations
// and evaluate integer dot products. Supported x86 CPUs additionally use
// AVX-512 VNNI/VL dot products. The NEON and VNNI layouts retain six-bit
// weights in six bits across four output rows. Each 256-value activation block uses the signed-peak
// Q8_K scale and ties-to-even rounding. The private representation stores the
// sums needed by Q4_K for each group of 32.
//
// ARM64 builds with the goai_iq4q8 tag also round IQ4_XS inputs to
// Q8_K for single-row decode and short prompt batches. This opt-in path
// can change token scores and generated text. Without the tag, IQ4_XS
// keeps its original floating-point inputs and double-precision sums.
//
// On ARM64, Q5_K projections preserve the GGUF single-row reduction order.
// On M2 Pro, Q8_0 projections borrow resident workers for narrow gates
// and for wider projections with at least four prompt rows.
// These paths use float32 activations and share weight decoding across
// prompt rows without quantizing the inputs.
//
// During long single-query float32 attention, the provider parks idle
// projection helpers before delegating the calculation to the CPU backend
// or handing it to another explicitly selected host kernel.
// A short visible window keeps the projection helpers available to the
// next matrix product.
//
// Quantized layers acquire each packed weight through backend.ResidentWeight.
// The handle owns a lossless snapshot. On first fallback it restores the
// original GGUF layout from that snapshot. Close releases both forms.
// Large matrix projections share native workers across resident handles.
// The last handle releases the worker threads.
//
// In plain terms, the model can spend more memory preparing its weights to
// decode one token at a time more quickly. Rounding activations to eight bits
// can change logits and generated tokens. On supported Apple CPUs, I8MM
// accelerates packed integer projections starting at two input rows.
//
// Further reading includes the GGML K-quant layouts and the Arm Architecture
// Reference Manual's Advanced SIMD dot-product instructions.
package cpuq8k
