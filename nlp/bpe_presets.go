package nlp

type bpeSplitMode uint8

const (
	bpeSplitGPT2 bpeSplitMode = iota
	bpeSplitLlama3
	bpeSplitQwen2
	bpeSplitQwen35
	bpeSplitGPT4o
	bpeSplitTekken
	bpeSplitHunyuanDense
	bpeSplitSpark
	bpeSplitHorizon
	bpeSplitSmolLM
	bpeSplitDeepSeek
)

type bpePreset struct {
	mode       bpeSplitMode
	wholePiece bool
}

var (
	bpeGPT2         = bpePreset{mode: bpeSplitGPT2}
	bpeLlama3       = bpePreset{mode: bpeSplitLlama3, wholePiece: true}
	bpeLlama3Merges = bpePreset{mode: bpeSplitLlama3}
	bpeQwen2        = bpePreset{mode: bpeSplitQwen2}
	bpeQwen35       = bpePreset{mode: bpeSplitQwen35}
	bpeQwen4        = bpePreset{mode: bpeSplitQwen35, wholePiece: true}
	bpeGPT4o        = bpePreset{mode: bpeSplitGPT4o}
	bpeInkling      = bpePreset{mode: bpeSplitGPT4o, wholePiece: true}
	bpeTekken       = bpePreset{mode: bpeSplitTekken, wholePiece: true}
	bpeHunyuanDense = bpePreset{mode: bpeSplitHunyuanDense}
	bpeSpark        = bpePreset{mode: bpeSplitSpark}
	bpeHorizon      = bpePreset{mode: bpeSplitHorizon}
	bpeSmolLM       = bpePreset{mode: bpeSplitSmolLM}
	bpeDeepSeek     = bpePreset{mode: bpeSplitDeepSeek}
)

// GGUF pre-tokenizer names follow llama.cpp's vocabulary definitions.
var ggufBPEPresets = map[string]*bpePreset{
	"": &bpeGPT2, "default": &bpeGPT2, "gpt2": &bpeGPT2, "gpt-2": &bpeGPT2,
	"granite-docling": &bpeGPT2, "gemma4": &bpeGPT2, "mpt": &bpeGPT2, "olmo": &bpeGPT2, "phi-2": &bpeGPT2,
	"llama-bpe": &bpeLlama3, "llama3": &bpeLlama3, "llama-v3": &bpeLlama3, "lfm2": &bpeLlama3,
	"dbrx": &bpeLlama3Merges, "smaug-bpe": &bpeLlama3Merges,
	"qwen2": &bpeQwen2, "hunyuan": &bpeQwen2, "stablelm2": &bpeQwen2, "deepseek-r1-qwen": &bpeQwen2,
	"qwen35": &bpeQwen35, "qwen4": &bpeQwen4,
	"gpt-4o": &bpeGPT4o, "llama4": &bpeGPT4o, "minimax-m2": &bpeGPT4o, "inkling2": &bpeInkling,
	"pixtral": &bpeTekken, "tekken": &bpeTekken,
	"hunyuan-dense": &bpeHunyuanDense, "deepseek-v3": &bpeHunyuanDense, "joyai-llm": &bpeHunyuanDense,
	"spark2_5": &bpeSpark, "k2-horizon": &bpeHorizon,
	"smollm": &bpeSmolLM, "starcoder": &bpeSmolLM, "refact": &bpeSmolLM, "command-r": &bpeSmolLM,
	"deepseek-llm": &bpeDeepSeek,
}

// A static dispatch keeps the Encode callback and its merge state on the stack.
func (mode bpeSplitMode) emitPieces(text string, emit func(string) bool) {
	switch mode {
	case bpeSplitLlama3:
		splitBPEWords(text, false, 3, false)(emit)
	case bpeSplitQwen2:
		splitBPEWords(text, false, 1, false)(emit)
	case bpeSplitQwen35:
		splitBPEWords(text, true, 1, false)(emit)
	case bpeSplitGPT4o:
		splitCaseAwareBPE(text, 3, true)(emit)
	case bpeSplitTekken:
		splitCaseAwareBPE(text, 1, false)(emit)
	case bpeSplitHunyuanDense:
		splitHunyuanDense(text, false)(emit)
	case bpeSplitSpark:
		splitHunyuanDense(text, true)(emit)
	case bpeSplitHorizon:
		splitBPEWords(text, true, 3, true)(emit)
	case bpeSplitSmolLM:
		splitGPT2SingleDigits(text)(emit)
	case bpeSplitDeepSeek:
		splitDeepSeekLegacy(text)(emit)
	default:
		gpt2SplitSeq(text)(emit)
	}
}
