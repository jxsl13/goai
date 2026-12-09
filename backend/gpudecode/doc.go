// Package gpudecode defines device storage, command recording and specialized
// decoder capabilities for inference drivers. A backend can implement
// [RecorderFactory] for recorded decoding, [LlamaGraphProvider] for graph
// replay, or [BatchedLlamaProvider] for paged multi-sequence decoding. The
// contracts use backend and tensor types, so a driver can implement them
// independently of the model package that chooses the next token.
//
// In plain terms, the driver keeps weights and attention caches on the device
// between tokens. The caller records operations over those buffers, waits for
// completion and reads the logits it needs. Recorded resources must stay live
// until their commands finish.
//
// The separate internal/gpudecode integration tests record a Metal decode and
// compare its logits with the NLP model's reference implementation.
//
// Further reading: Pope et al., “Efficiently Scaling Transformer Inference”
// (MLSys 2023), discusses batching and the cost of moving weights and caches.
// Kwon et al., “Efficient Memory Management for Large Language Model Serving
// with PagedAttention” (SOSP 2023), explains the paged KV state represented
// by [BatchSequence].
package gpudecode
