package nlp

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/ggufdispatch"
)

// QuantModel is a quantized model that generates tokens from a prompt.
type QuantModel interface {
	Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error)
	Close() error
}

// QuantModelFromGGUF loads a quantized decoder by its general.architecture.
// Keep raw open until the model has been closed.
func QuantModelFromGGUF(raw *gguf.RawFileHandle) (QuantModel, error) {
	loader, err := ggufdispatch.Select(raw, "nlp", quantGGUFDecoders)
	if err != nil {
		return nil, err
	}
	return loader(raw)
}

// QuantDenseFromMappedGGUF loads a Llama-style decoder with a row-decoded
// token embedding. Keep raw open until all users of the model have finished.
func QuantDenseFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantLlama, error) {
	load, err := ggufdispatch.Select(raw, "nlp dense", quantDenseMappedGGUFDecoders)
	if err != nil {
		return nil, err
	}
	return load(raw.Metadata, raw.Tensors)
}

// QuantQwen3ASRFromGGUF loads the Qwen3-ASR text decoder from its qwen3vl
// GGUF. Keep the weight mapping open while using it. Speech rows have ordinary
// sequential positions on all rotary axes and no DeepStack features.
func QuantQwen3ASRFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	if meta["qwen3vl.n_deepstack_layers"] != uint32(0) ||
		!slices.Contains(tokens, any("<|audio_start|>")) || !slices.Contains(tokens, any("<|audio_end|>")) ||
		!slices.Contains(tokens, any("<asr_text>")) {
		return nil, fmt.Errorf("nlp: qwen3vl requires a Qwen3-ASR checkpoint without DeepStack")
	}
	return quantLlamaArchFromGGUF("qwen3vl", meta, tensors, true)
}

var quantDenseMappedGGUFDecoders = map[string]func(map[string]any, map[string]gguf.QuantTensor) (*QuantLlama, error){
	"granite": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantGraniteFromGGUF(meta, tensors, true)
	},
	"hunyuan-dense": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantLlamaArchFromGGUF("hunyuan-dense", meta, tensors, true)
	},
	"k2-horizon": quantK2HorizonFromGGUF,
	"llama": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantLlamaFromGGUF(meta, tensors, true)
	},
	"paddleocr": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantPaddleOCRFromGGUF(meta, tensors, true)
	},
	"phi3": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantPhi3FromGGUF(meta, tensors, true)
	},
	"qwen2": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantLlamaArchFromGGUF("qwen2", meta, tensors, true)
	},
	"qwen3vl": QuantQwen3ASRFromGGUF,
	"qwen3": func(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
		return quantLlamaArchFromGGUF("qwen3", meta, tensors, true)
	},
}

type quantGGUFDecoder func(*gguf.RawFileHandle) (QuantModel, error)

func quantGGUFLoader[M QuantModel](load func(map[string]any, map[string]gguf.QuantTensor) (M, error)) quantGGUFDecoder {
	return quantMappedGGUFLoader(func(raw *gguf.RawFileHandle) (M, error) {
		return load(raw.Metadata, raw.Tensors)
	})
}

func quantMappedGGUFLoader[M QuantModel](load func(*gguf.RawFileHandle) (M, error)) quantGGUFDecoder {
	return func(raw *gguf.RawFileHandle) (QuantModel, error) {
		model, err := load(raw)
		if err != nil {
			return nil, err
		}
		return model, nil
	}
}

var quantGGUFDecoders = map[string]quantGGUFDecoder{
	"command-r":      quantGGUFLoader(QuantCohereFromGGUF),
	"deepseek2":      quantMappedGGUFLoader(QuantDeepSeekV2FromMappedGGUF),
	"deepseek4":      quantMappedGGUFLoader(QuantDeepSeekV4FromGGUF),
	"falcon":         quantGGUFLoader(QuantFalconFromGGUF),
	"gemma":          quantGGUFLoader(QuantGemmaFromGGUF),
	"gemma2":         quantGGUFLoader(QuantGemma2FromGGUF),
	"gemma3":         quantMappedGGUFLoader(loadQuantGemmaText),
	"gemma4":         quantMappedGGUFLoader(loadQuantGemmaText),
	"gpt-oss":        quantMappedGGUFLoader(loadQuantGPTOSS),
	"gptneox":        quantGGUFLoader(QuantGPTNeoXFromGGUF),
	"granite":        quantGGUFLoader(QuantGraniteFromGGUF),
	"hunyuan-dense":  quantMappedGGUFLoader(QuantDenseFromMappedGGUF),
	"jamba":          quantGGUFLoader(QuantJambaFromGGUF),
	"k2-horizon":     quantMappedGGUFLoader(quantK2HorizonFromMappedGGUF),
	"lfm2":           quantMappedGGUFLoader(loadQuantLFM),
	"lfm2moe":        quantMappedGGUFLoader(loadQuantLFM),
	"lfm3":           quantMappedGGUFLoader(loadQuantLFM),
	"llama":          quantMappedGGUFLoader(QuantDenseFromMappedGGUF),
	"mamba":          quantGGUFLoader(QuantMambaFromGGUF),
	"mamba2":         quantGGUFLoader(QuantMamba2FromGGUF),
	"mixtral":        quantMappedGGUFLoader(QuantMixtralFromMappedGGUF),
	"mpt":            quantGGUFLoader(QuantMPTFromGGUF),
	"nemotron":       quantMappedGGUFLoader(QuantNemotronFromMappedGGUF),
	"nemotron_h":     quantMappedGGUFLoader(loadQuantNemotronH),
	"nemotron_h_moe": quantMappedGGUFLoader(loadQuantNemotronH),
	"olmo2":          quantGGUFLoader(QuantOLMo2FromGGUF),
	"paddleocr":      quantMappedGGUFLoader(QuantDenseFromMappedGGUF),
	"phi3":           quantGGUFLoader(QuantPhi3FromGGUF),
	"qwen2":          quantGGUFLoader(QuantQwen2FromGGUF),
	"qwen2moe":       quantMappedGGUFLoader(QuantQwen2MoEFromMappedGGUF),
	"qwen3vl":        quantMappedGGUFLoader(QuantDenseFromMappedGGUF),
	"qwen3":          quantGGUFLoader(QuantQwen3FromGGUF),
	"qwen35":         quantGGUFLoader(QuantQwen35FromGGUF),
	"qwen35moe":      quantGGUFLoader(QuantQwen35FromGGUF),
	"qwen4exp":       quantMappedGGUFLoader(QuantQwen4FromGGUF),
	"qwen3moe":       quantMappedGGUFLoader(QuantQwen3MoEFromMappedGGUF),
	"spark2_5":       quantMappedGGUFLoader(loadQuantSpark),
	"stablelm":       quantGGUFLoader(QuantStableLMFromGGUF),
	"starcoder2":     quantGGUFLoader(QuantStarCoder2FromGGUF),

	"inkling2_loop": quantMappedGGUFLoader(loadQuantInkling2),
}
