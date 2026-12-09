//go:build cuda && cgo && (linux || windows)

package llamagpu

import (
	_ "github.com/jxsl13/goai/backend/cuda"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// GraphLlamaDecoder is the legacy name for [gpu.GraphLlamaDecoder].
type GraphLlamaDecoder = gpu.GraphLlamaDecoder

// NewBertCUDA calls [gpu.NewBertCUDA].
func NewBertCUDA(m *nlp.Bert) (*GPUBert, error) {
	return gpu.NewBertCUDA(m)
}

// NewBertQ8CUDA calls [gpu.NewBertQ8CUDA].
func NewBertQ8CUDA(m *nlp.Bert) (*GPUBert, error) {
	return gpu.NewBertQ8CUDA(m)
}

// NewCUDA calls [gpu.NewCUDA].
func NewCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewCUDA(m)
}

// NewCohereCUDA calls [gpu.NewCohereCUDA].
func NewCohereCUDA(m *nlp.Cohere) (*Decoder, error) {
	return gpu.NewCohereCUDA(m)
}

// NewCohereQ8CUDA calls [gpu.NewCohereQ8CUDA].
func NewCohereQ8CUDA(m *nlp.Cohere) (*Decoder, error) {
	return gpu.NewCohereQ8CUDA(m)
}

// NewDeepSeekV2CUDA calls [gpu.NewDeepSeekV2CUDA].
func NewDeepSeekV2CUDA(m *nlp.DeepSeekV2) (*Decoder, error) {
	return gpu.NewDeepSeekV2CUDA(m)
}

// NewDeepSeekV2Q8CUDA calls [gpu.NewDeepSeekV2Q8CUDA].
func NewDeepSeekV2Q8CUDA(m *nlp.DeepSeekV2) (*Decoder, error) {
	return gpu.NewDeepSeekV2Q8CUDA(m)
}

// NewFalconCUDA calls [gpu.NewFalconCUDA].
func NewFalconCUDA(m *nlp.Falcon) (*Decoder, error) {
	return gpu.NewFalconCUDA(m)
}

// NewFalconQ8CUDA calls [gpu.NewFalconQ8CUDA].
func NewFalconQ8CUDA(m *nlp.Falcon) (*Decoder, error) {
	return gpu.NewFalconQ8CUDA(m)
}

// NewGPTCUDA calls [gpu.NewGPTCUDA].
func NewGPTCUDA(m *nlp.GPT) (*GPTDecoder, error) {
	return gpu.NewGPTCUDA(m)
}

// NewGPTNeoXCUDA calls [gpu.NewGPTNeoXCUDA].
func NewGPTNeoXCUDA(m *nlp.GPTNeoX) (*Decoder, error) {
	return gpu.NewGPTNeoXCUDA(m)
}

// NewGPTNeoXQ8CUDA calls [gpu.NewGPTNeoXQ8CUDA].
func NewGPTNeoXQ8CUDA(m *nlp.GPTNeoX) (*Decoder, error) {
	return gpu.NewGPTNeoXQ8CUDA(m)
}

// NewGemma2CUDA calls [gpu.NewGemma2CUDA].
func NewGemma2CUDA(m *nlp.Gemma2) (*Decoder, error) {
	return gpu.NewGemma2CUDA(m)
}

// NewGemma2Q8CUDA calls [gpu.NewGemma2Q8CUDA].
func NewGemma2Q8CUDA(m *nlp.Gemma2) (*Decoder, error) {
	return gpu.NewGemma2Q8CUDA(m)
}

// NewGemmaCUDA calls [gpu.NewGemmaCUDA].
func NewGemmaCUDA(m *nlp.Gemma) (*Decoder, error) {
	return gpu.NewGemmaCUDA(m)
}

// NewGemmaQ8CUDA calls [gpu.NewGemmaQ8CUDA].
func NewGemmaQ8CUDA(m *nlp.Gemma) (*Decoder, error) {
	return gpu.NewGemmaQ8CUDA(m)
}

// NewGraniteCUDA calls [gpu.NewGraniteCUDA].
func NewGraniteCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewGraniteCUDA(m)
}

// NewGraniteMoECUDA calls [gpu.NewGraniteMoECUDA].
func NewGraniteMoECUDA(m *nlp.GraniteMoE) (*Decoder, error) {
	return gpu.NewGraniteMoECUDA(m)
}

// NewGraniteMoEQ8CUDA calls [gpu.NewGraniteMoEQ8CUDA].
func NewGraniteMoEQ8CUDA(m *nlp.GraniteMoE) (*Decoder, error) {
	return gpu.NewGraniteMoEQ8CUDA(m)
}

// NewGraniteQ8CUDA calls [gpu.NewGraniteQ8CUDA].
func NewGraniteQ8CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewGraniteQ8CUDA(m)
}

// NewJambaCUDA calls [gpu.NewJambaCUDA].
func NewJambaCUDA(m *nlp.Jamba) (*Decoder, error) {
	return gpu.NewJambaCUDA(m)
}

// NewJambaQ8CUDA calls [gpu.NewJambaQ8CUDA].
func NewJambaQ8CUDA(m *nlp.Jamba) (*Decoder, error) {
	return gpu.NewJambaQ8CUDA(m)
}

// NewLlamaQ4KCUDA calls [gpu.NewLlamaQ4KCUDA].
func NewLlamaQ4KCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewLlamaQ4KCUDA(m)
}

// NewLlamaQ4KGraphCUDA calls [gpu.NewLlamaQ4KGraphCUDA].
func NewLlamaQ4KGraphCUDA(m *nlp.Llama, maxLen int) (*GraphLlamaDecoder, error) {
	return gpu.NewLlamaQ4KGraphCUDA(m, maxLen)
}

// NewLlamaQ4KGraphCUDAF16 calls [gpu.NewLlamaQ4KGraphCUDAF16].
func NewLlamaQ4KGraphCUDAF16(m *nlp.Llama, maxLen int) (*GraphLlamaDecoder, error) {
	return gpu.NewLlamaQ4KGraphCUDAF16(m, maxLen)
}

// NewLlamaQ8CUDA calls [gpu.NewLlamaQ8CUDA].
func NewLlamaQ8CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewLlamaQ8CUDA(m)
}

// NewMPTCUDA calls [gpu.NewMPTCUDA].
func NewMPTCUDA(m *nlp.MPT) (*Decoder, error) {
	return gpu.NewMPTCUDA(m)
}

// NewMPTQ8CUDA calls [gpu.NewMPTQ8CUDA].
func NewMPTQ8CUDA(m *nlp.MPT) (*Decoder, error) {
	return gpu.NewMPTQ8CUDA(m)
}

// NewMamba2CUDA calls [gpu.NewMamba2CUDA].
func NewMamba2CUDA(m *nlp.Mamba2) (*Decoder, error) {
	return gpu.NewMamba2CUDA(m)
}

// NewMamba2Q8CUDA calls [gpu.NewMamba2Q8CUDA].
func NewMamba2Q8CUDA(m *nlp.Mamba2) (*Decoder, error) {
	return gpu.NewMamba2Q8CUDA(m)
}

// NewMambaCUDA calls [gpu.NewMambaCUDA].
func NewMambaCUDA(m *nlp.Mamba) (*Decoder, error) {
	return gpu.NewMambaCUDA(m)
}

// NewMambaQ8CUDA calls [gpu.NewMambaQ8CUDA].
func NewMambaQ8CUDA(m *nlp.Mamba) (*Decoder, error) {
	return gpu.NewMambaQ8CUDA(m)
}

// NewMixtralCUDA calls [gpu.NewMixtralCUDA].
func NewMixtralCUDA(m *nlp.Mixtral) (*Decoder, error) {
	return gpu.NewMixtralCUDA(m)
}

// NewMixtralQ4KCUDA calls [gpu.NewMixtralQ4KCUDA].
func NewMixtralQ4KCUDA(m *nlp.Mixtral) (*Decoder, error) {
	return gpu.NewMixtralQ4KCUDA(m)
}

// NewMixtralQ8CUDA calls [gpu.NewMixtralQ8CUDA].
func NewMixtralQ8CUDA(m *nlp.Mixtral) (*Decoder, error) {
	return gpu.NewMixtralQ8CUDA(m)
}

// NewNemotronCUDA calls [gpu.NewNemotronCUDA].
func NewNemotronCUDA(m *nlp.Nemotron) (*Decoder, error) {
	return gpu.NewNemotronCUDA(m)
}

// NewNemotronQ8CUDA calls [gpu.NewNemotronQ8CUDA].
func NewNemotronQ8CUDA(m *nlp.Nemotron) (*Decoder, error) {
	return gpu.NewNemotronQ8CUDA(m)
}

// NewOLMo2CUDA calls [gpu.NewOLMo2CUDA].
func NewOLMo2CUDA(m *nlp.OLMo2) (*Decoder, error) {
	return gpu.NewOLMo2CUDA(m)
}

// NewOLMo2Q8CUDA calls [gpu.NewOLMo2Q8CUDA].
func NewOLMo2Q8CUDA(m *nlp.OLMo2) (*Decoder, error) {
	return gpu.NewOLMo2Q8CUDA(m)
}

// NewOLMoECUDA calls [gpu.NewOLMoECUDA].
func NewOLMoECUDA(m *nlp.OLMoE) (*Decoder, error) {
	return gpu.NewOLMoECUDA(m)
}

// NewOLMoEQ8CUDA calls [gpu.NewOLMoEQ8CUDA].
func NewOLMoEQ8CUDA(m *nlp.OLMoE) (*Decoder, error) {
	return gpu.NewOLMoEQ8CUDA(m)
}

// NewPhi3CUDA calls [gpu.NewPhi3CUDA].
func NewPhi3CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewPhi3CUDA(m)
}

// NewPhi3Q4KCUDA calls [gpu.NewPhi3Q4KCUDA].
func NewPhi3Q4KCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewPhi3Q4KCUDA(m)
}

// NewPhi3Q8CUDA calls [gpu.NewPhi3Q8CUDA].
func NewPhi3Q8CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewPhi3Q8CUDA(m)
}

// NewPhiCUDA calls [gpu.NewPhiCUDA].
func NewPhiCUDA(m *nlp.Phi) (*Decoder, error) {
	return gpu.NewPhiCUDA(m)
}

// NewPhiQ8CUDA calls [gpu.NewPhiQ8CUDA].
func NewPhiQ8CUDA(m *nlp.Phi) (*Decoder, error) {
	return gpu.NewPhiQ8CUDA(m)
}

// NewQuantCUDA calls [gpu.NewQuantCUDA].
func NewQuantCUDA(m *nlp.QuantLlama) (*Decoder, error) {
	return gpu.NewQuantCUDA(m)
}

// NewQwen2CUDA calls [gpu.NewQwen2CUDA].
func NewQwen2CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen2CUDA(m)
}

// NewQwen2MoECUDA calls [gpu.NewQwen2MoECUDA].
func NewQwen2MoECUDA(m *nlp.Qwen2MoE) (*Decoder, error) {
	return gpu.NewQwen2MoECUDA(m)
}

// NewQwen2MoEQ8CUDA calls [gpu.NewQwen2MoEQ8CUDA].
func NewQwen2MoEQ8CUDA(m *nlp.Qwen2MoE) (*Decoder, error) {
	return gpu.NewQwen2MoEQ8CUDA(m)
}

// NewQwen2Q4KCUDA calls [gpu.NewQwen2Q4KCUDA].
func NewQwen2Q4KCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen2Q4KCUDA(m)
}

// NewQwen2Q8CUDA calls [gpu.NewQwen2Q8CUDA].
func NewQwen2Q8CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen2Q8CUDA(m)
}

// NewQwen3CUDA calls [gpu.NewQwen3CUDA].
func NewQwen3CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen3CUDA(m)
}

// NewQwen3MoECUDA calls [gpu.NewQwen3MoECUDA].
func NewQwen3MoECUDA(m *nlp.Mixtral) (*Decoder, error) {
	return gpu.NewQwen3MoECUDA(m)
}

// NewQwen3MoEQ8CUDA calls [gpu.NewQwen3MoEQ8CUDA].
func NewQwen3MoEQ8CUDA(m *nlp.Mixtral) (*Decoder, error) {
	return gpu.NewQwen3MoEQ8CUDA(m)
}

// NewQwen3Q4KCUDA calls [gpu.NewQwen3Q4KCUDA].
func NewQwen3Q4KCUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen3Q4KCUDA(m)
}

// NewQwen3Q8CUDA calls [gpu.NewQwen3Q8CUDA].
func NewQwen3Q8CUDA(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewQwen3Q8CUDA(m)
}

// NewRWKVCUDA calls [gpu.NewRWKVCUDA].
func NewRWKVCUDA(m *nlp.RWKV) (*Decoder, error) {
	return gpu.NewRWKVCUDA(m)
}

// NewRWKVQ8CUDA calls [gpu.NewRWKVQ8CUDA].
func NewRWKVQ8CUDA(m *nlp.RWKV) (*Decoder, error) {
	return gpu.NewRWKVQ8CUDA(m)
}

// NewStableLMCUDA calls [gpu.NewStableLMCUDA].
func NewStableLMCUDA(m *nlp.StableLM) (*Decoder, error) {
	return gpu.NewStableLMCUDA(m)
}

// NewStableLMQ8CUDA calls [gpu.NewStableLMQ8CUDA].
func NewStableLMQ8CUDA(m *nlp.StableLM) (*Decoder, error) {
	return gpu.NewStableLMQ8CUDA(m)
}

// NewStarCoder2CUDA calls [gpu.NewStarCoder2CUDA].
func NewStarCoder2CUDA(m *nlp.StarCoder2) (*Decoder, error) {
	return gpu.NewStarCoder2CUDA(m)
}

// NewStarCoder2Q8CUDA calls [gpu.NewStarCoder2Q8CUDA].
func NewStarCoder2Q8CUDA(m *nlp.StarCoder2) (*Decoder, error) {
	return gpu.NewStarCoder2Q8CUDA(m)
}

// NewT5CUDA calls [gpu.NewT5CUDA].
func NewT5CUDA(m *nlp.T5) (*GPUT5, error) {
	return gpu.NewT5CUDA(m)
}

// NewT5DecoderCUDA calls [gpu.NewT5DecoderCUDA].
func NewT5DecoderCUDA(m *nlp.T5Decoder) (*GPUT5Decoder, error) {
	return gpu.NewT5DecoderCUDA(m)
}

// NewT5DecoderQ8CUDA calls [gpu.NewT5DecoderQ8CUDA].
func NewT5DecoderQ8CUDA(m *nlp.T5Decoder) (*GPUT5Decoder, error) {
	return gpu.NewT5DecoderQ8CUDA(m)
}

// NewT5Q8CUDA calls [gpu.NewT5Q8CUDA].
func NewT5Q8CUDA(m *nlp.T5) (*GPUT5, error) {
	return gpu.NewT5Q8CUDA(m)
}
