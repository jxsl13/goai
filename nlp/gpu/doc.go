// Package gpu runs GPU-resident inference for NLP models, including Llama,
// GPT, Mixtral, BERT, T5, and recurrent language models. It belongs to the NLP
// domain layer. Models, sampling, and generation live here and in package nlp.
// Registered device backends allocate the buffers and execute work through the
// public [github.com/jxsl13/goai/backend/gpudecode] contracts.
//
// Import the root goai package to register drivers. Metal needs cgo on macOS;
// CUDA and Vulkan use explicit build tags and cgo on supported platforms.
// The domain API compiles with cgo disabled. Generation algorithms also work
// with a caller-supplied [Stepper].
//
// Applications moving from github.com/jxsl13/goai/llamagpu import this package.
// [New], [NewGPT], and [NewQuant] follow backend preference order. Use
// [NewMetal], [NewGPTMetal], or [NewQuantMetal] to select Metal explicitly.
// [NewBatchedDecoderF16] returns the device contract
// [github.com/jxsl13/goai/backend/gpudecode.BatchedLlama].
//
// In plain terms, the weights stay on the GPU while successive tokens are generated.
//
// Further reading: Pope et al., “Efficiently Scaling Transformer Inference” (2022), and
// Dao et al., “FlashAttention” (2022), for the execution and memory model.
package gpu
