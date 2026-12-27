// Package apicheck enforces the public-API documentation gate (§C13, §V19): every
// exported symbol in a public (non-internal) package must carry a godoc comment,
// and every user-facing package must ship at least one runnable Example. It works
// by parsing source with go/ast (it never imports the packages), so build-tagged
// cgo backends are checked too. Run via `make apicheck` before commit/push.
package apicheck

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// exampleExempt lists module-relative package dirs that need NOT ship an Example:
// the root registration shims and the backend implementation subpackages, which
// are activated by blank import and expose no user-called API surface.
var exampleExempt = map[string]bool{
	".":                 true, // top-level register_*.go blank-import shims
	"backend/ref":       true,
	"backend/cpu":       true,
	"backend/cuda":      true,
	"backend/metal":     true,
	"backend/vulkan":    true,
	"backend/npu":       true,
	"internal/bench":    true,
	"internal/npy":      true,
	"internal/simd":     true,
	"internal/apicheck": true,
}

// typeExampleExempt lists "pkg.Type" entries that need NOT ship a runnable
// Example — types where a standalone usage example is not meaningful (interfaces,
// tiny config/option structs, error/marker types). This is the "where meaningful"
// escape hatch for the per-type example rule (§C13/§V19); keep it short and each
// entry justified.
// methodExampleExempt lists "pkg.Type.Method" entries that need NOT be exercised
// in a runnable Example (§C13 "where meaningful" — the justification lives on each
// entry; trivial accessors already visible through their type's example, contract
// methods like Params() shown across the optimizer examples, etc.).
var methodExampleExempt = map[string]bool{
	"backend.Name.String": true, // fmt.Stringer contract — invoked implicitly by every Printf in the examples
}

var typeExampleExempt = map[string]bool{
	"backend/gpudecode.MoEExpert":            true, // used to build the resident expert bank in ExampleMoERecorder
	"backend/gpudecode.MoEFactory":           true, // uploads the expert bank in ExampleMoERecorder
	"backend/gpudecode.BlockIndex":           true, // argument of HybridStreamRecorder; needs a paged KV pool
	"backend/gpudecode.StreamShape":          true, // argument of HybridStreamRecorder
	"backend/gpudecode.HybridStreamRecorder": true, // a recorder interface that the Metal Qwen4 decoder uses; needs a GPU and a checkpoint
	"backend/gpudecode.ExpertStream":         true, // a driver interface that WithMetalExpertStream uses; needs a checkpoint with experts
	"format/safetensors.TensorInfo":          true, // plain header descriptor; exercised via ExampleLoadTensor (Names)
	"backend.Op":                             true, // opcode enum; shown via ops/nn examples, not per-op
	"nlp/gpu.Stepper":                        true, // parameter-constraint interface (Decoder/GPTDecoder); shown via ExampleSpeculativeGenerate
	"nlp/gpu.HiddenStepper":                  true, // parameter-constraint interface (Decoder/GPTDecoder + StepHidden); consumed by MedusaGenerate
	"backend.Attrs":                          true, // internal op-parameter bag
	"backend.Kernel":                         true, // function type (backend author surface)
	"backend.Backend":                        true, // backend-author interface, not user-called
	"backend.Recorder":                       true, // autograd-integration interface
	"backend.QuantMatMuler":                  true, // optional accelerator capability; shown via nn.QuantLinear
	"backend.ResidentWeight":                 true, // resident-weight handle interface; shown via nn.QuantLinear
	"backend.ResidentQuantMatMuler":          true, // optional resident-upload capability; shown via nn.QuantLinear
	"backend.Context":                        true, // plumbing; used implicitly by every op example
	"tensor.Dtype":                           true, // scalar enum
	"tensor.DeviceKind":                      true, // device enum
	"tensor.Device":                          true, // interface; construction is internal
	"tensor.Shape":                           true, // used throughout every tensor example
	"tensor.Pool":                            true, // allocator internals
	"tensor.Allocator":                       true, // interface; construction is internal
	"tensor.Storage":                         true, // interface (type-erased backing store)
	"tensor.PoolOption":                      true, // functional-option type (shown via its setters)
	"tensor.Strides":                         true, // []int stride vector, used implicitly everywhere
	"autograd.Op":                            true, // re-export alias
	"autograd.VJP":                           true, // VJP-rule function type (backend/kernel-author surface)
	"autograd.VJPMulti":                      true, // multi-output VJP-rule function type (backend/kernel-author surface)
	"autograd.Variable":                      true, // internal tape graph node; users work with Tensor+Tape
	"nlp.NextLogits":                         true, // callback function type (shown in BeamSearch example)
	"nlp.JacobiStep":                         true, // callback function type (shown in ExampleJacobiDecode)
	"nlp.SamplerOption":                      true, // functional-option type (shown via WithTemperature etc.)
	"nlp.GenerateOption":                     true, // functional-option type (shown via WithBackend, §T361)
	"nlp/gpu.MetalGGUFOption":                true, // cache option exercised on the DeepSeek GGUF fixture
	"nlp.MirostatOption":                     true, // functional-option type (shown via WithMirostatTau etc.)
	"nlp.UnigramOption":                      true, // functional-option type (shown via WithUnigram* setters)
	"nlp.BPEOption":                          true, // functional-option type (shown via WithBPEUnkID)
	"nlp.WatermarkOption":                    true, // functional-option type (shown via WithWatermarkGamma etc.)
	"nlp.WordPieceOption":                    true, // functional-option type (shown via WithWordPieceUnk etc.)
	"nlp.MedusaHeadsOption":                  true, // functional-option type (shown via WithMedusaHeadsDtype)
	"nlp.EagleHeadOption":                    true, // functional-option type (shown via WithEagleFFNMult)
	"nlp.CoconutOption":                      true, // functional-option type (shown via WithCoconutMarkers/WithCoconutPause)
	"nlp.ChatRenderOption":                   true, // functional-option type (shown via WithGenerationPrompt/WithoutBOS)
	"nlp.RerankResult":                       true, // plain result record returned by CosineRerank; shown in its examples
	"backend.OffloadPlan":                    true, // plain result record returned by PlanOffload; shown in ExamplePlanOffload
	"backend.MemoryProber":                   true, // optional device-memory capability interface (backend-author surface), consumed by ProbeBudgets
	"vision.CNNOption":                       true, // functional-option type (shown via WithChannels/WithKernel/WithDtype)
	"vision.ViTOption":                       true, // functional-option type (shown via WithViTDim/WithViTHeads etc.)
	"vision.MLPMixerOption":                  true, // functional-option type (shown via WithMixerHidden/WithMixerLayers etc.)
	"vision.SwinOption":                      true, // functional-option type (shown via WithSwinMLPRatio/WithSwinChannels/WithSwinRelativeBias)
	"vision.MAEOption":                       true, // functional-option type (shown via WithMAEMaskRatio/WithMAEDim etc.)
	"classic.GBMOption":                      true, // functional-option type (shown via WithGBMNEstimators/WithGBMLearningRate etc.)
	"classic.Criterion":                      true, // impurity enum (Gini/Entropy/MSE); shown via the tree examples
	"classic.TreeOption":                     true, // functional-option type (shown via WithMaxDepth/WithCriterion etc.)
	"classic.ForestOption":                   true, // functional-option type (shown via WithNumTrees/WithSeed/WithMaxFeatures etc.)
	"classic.SVMOption":                      true, // functional-option type (shown via WithSVMC/WithSVMKernel etc. in ExampleSVC)
	"classic.SVMKernel":                      true, // kernel enum (SVMKernelLinear/RBF/Poly, shown in ExampleSVC)
	"classic.KNNOption":                      true, // functional-option type (shown via WithKNNK/WithKNNWeights/WithKNNMetric in ExampleKNNClassifier)
	"classic.KNNMetric":                      true, // distance enum (KNNEuclidean/KNNManhattan; shown via WithKNNMetric)
	"classic.KNNWeights":                     true, // neighbour-weighting enum (KNNUniform/KNNDistance; shown via WithKNNWeights)
	"classic.NBOption":                       true, // functional-option type (shown via WithNBVarSmoothing)
	"classic.GMMOption":                      true, // functional-option type (shown via WithGMMComponents/WithGMMCovariance etc. in ExampleGaussianMixture)
	"classic.GMMCovariance":                  true, // covariance enum (GMMDiag/GMMFull, shown in ExampleGaussianMixture)
	"classic.DBSCANOption":                   true, // functional-option type (shown via WithDBSCANEps/WithDBSCANMinSamples etc. in ExampleDBSCAN)
	"classic.DBSCANMetric":                   true, // metric enum (DBSCANEuclidean/DBSCANManhattan, shown in ExampleDBSCAN)
	"nlp.Beam":                               true, // returned by BeamSearch, shown in ExampleBeamSearch
	"nlp.Block":                              true, // internal transformer block (part of GPT)
	"nlp.LlamaBlock":                         true, // internal transformer block (part of Llama, shown in ExampleLlama)
	"nlp.QuantBlock":                         true, // quantized transformer block (part of QuantLlama, shown in ExampleQuantLlama)
	"nn.QuantSwiGLU":                         true, // quantized FFN sublayer (part of QuantLlama, shown in ExampleQuantLlama)
	"nlp.GPTConfig":                          true, // config struct
	"nlp.GPT":                                true, // needs safetensors weight fixtures; covered by GPT tests
	"nlp.KVCache":                            true, // decode state; needs a full model, covered by decode tests
	"nlp.CLABlock":                           true, // internal cross-layer-attention block (part of CLA, shown in ExampleCLA)
	"nlp.CLACache":                           true, // CLA decode state (Layers/Share slots), covered by CLA decode tests
	"nlp.LlamaCache":                         true, // Llama decode state; needs a full model, covered by llama_decode tests
	"nlp.StreamCache":                        true, // StreamingLLM decode state; needs a full model, covered by streaming tests
	"nlp.Tokenizer":                          true, // needs a GPT-2 vocab fixture; covered by tokenizer tests
	"nlp.MHA":                                true, // needs four projection matrices; used within GPT/decode
	"nlp.BertLayer":                          true, // internal transformer layer (part of Bert, shown in ExampleBert)
	"nlp.CohereBlock":                        true, // internal transformer block (part of Cohere)
	"nlp.DeepSeekV2Block":                    true, // internal transformer block (part of DeepSeekV2)
	"nlp.FalconBlock":                        true, // internal transformer block (part of Falcon)
	"nlp.GPTNeoXBlock":                       true, // internal transformer block (part of GPTNeoX)
	"nlp.GemmaBlock":                         true, // internal transformer block (part of Gemma)
	"nlp.Gemma2Block":                        true, // internal transformer block (part of Gemma2)
	"nlp.GraniteMoeBlock":                    true, // internal transformer block (part of GraniteMoe)
	"nlp.JambaAttention":                     true, // internal attention sublayer (part of Jamba)
	"nlp.JambaLayer":                         true, // internal hybrid layer (part of Jamba)
	"nlp.JambaMixer":                         true, // internal Mamba mixer sublayer (part of Jamba)
	"nlp.JambaMoE":                           true, // internal MoE sublayer (part of Jamba)
	"nlp.MPTBlock":                           true, // internal transformer block (part of MPT)
	"nlp.MambaLayer":                         true, // internal SSM layer (part of Mamba)
	"nlp.Mamba2Layer":                        true, // internal SSM layer (part of Mamba2)
	"nlp.Mamba2Mixer":                        true, // internal SSD mixer sublayer (part of Mamba2)
	"nlp.MixtralBlock":                       true, // internal transformer block (part of Mixtral)
	"nlp.NemotronBlock":                      true, // internal transformer block (part of Nemotron)
	"nlp.OLMo2Block":                         true, // internal transformer block (part of OLMo2)
	"nlp.OLMoEBlock":                         true, // internal transformer block (part of OLMoE)
	"nlp.PhiBlock":                           true, // internal transformer block (part of Phi)
	"nlp.Qwen2MoeBlock":                      true, // internal transformer block (part of Qwen2Moe)
	"nlp.StableLMBlock":                      true, // internal transformer block (part of StableLM)
	"nlp.StarCoder2Block":                    true, // internal transformer block (part of StarCoder2)
	"nlp.T5DecoderBlock":                     true, // internal transformer block (part of T5Decoder)
	"nlp.QuantCohereBlock":                   true, // quantized transformer block (part of QuantCohere)
	"nlp.QuantDeepSeekMoE":                   true, // quantized MoE sublayer (part of QuantDeepSeekV2)
	"nlp.QuantDeepSeekV2Block":               true, // quantized transformer block (part of QuantDeepSeekV2)
	"nlp.QuantFalconBlock":                   true, // quantized transformer block (part of QuantFalcon)
	"nlp.QuantGPTNeoXBlock":                  true, // quantized transformer block (part of QuantGPTNeoX)
	"nlp.QuantGeGLU":                         true, // quantized FFN sublayer (part of QuantGemma)
	"nlp.QuantGemmaBlock":                    true, // quantized transformer block (part of QuantGemma)
	"nlp.QuantGemma2Block":                   true, // quantized transformer block (part of QuantGemma2)
	"nlp.QuantJambaAttention":                true, // quantized attention sublayer (part of QuantJamba)
	"nlp.QuantJambaLayer":                    true, // quantized hybrid layer (part of QuantJamba)
	"nlp.QuantJambaMixer":                    true, // quantized Mamba mixer sublayer (part of QuantJamba)
	"nlp.QuantJambaMoE":                      true, // quantized MoE sublayer (part of QuantJamba)
	"nlp.QuantQwen35Attention":               true, // gated attention sublayer (part of QuantQwen35)
	"nlp.QuantQwen35DeltaNet":                true, // Gated DeltaNet sublayer (part of QuantQwen35)
	"nlp.QuantQwen35Layer":                   true, // hybrid layer (part of QuantQwen35)
	"nlp.Qwen35Config":                       true, // geometry read from GGUF metadata (shown in ExampleQuantQwen35)
	"nlp.Qwen35DecodeState":                  true, // opaque decode state (see ExampleQuantQwen35_DecodeStep)
	"nlp.DeepSeekV4Config":                   true, // geometry read from GGUF metadata (shown in ExampleQuantDeepSeekV4)
	"nlp.DeepSeekV4DecodeState":              true, // opaque decode state (see ExampleQuantDeepSeekV4_DecodeStep)
	"nlp.DeepSeekV4HyperConnection":          true, // stream mixing weights (part of QuantDeepSeekV4)
	"nlp.QuantDeepSeekV4Attention":           true, // attention projections (part of QuantDeepSeekV4)
	"nlp.QuantDeepSeekV4Compressor":          true, // block compressor (part of QuantDeepSeekV4)
	"nlp.QuantDeepSeekV4Layer":               true, // transformer block (part of QuantDeepSeekV4)
	"nlp.QuantDeepSeekV4MoE":                 true, // routed experts (part of QuantDeepSeekV4)
	"nlp.QuantQwen4Index":                    true, // block selection (part of QuantQwen4)
	"nlp.QuantQwen4Layer":                    true, // hybrid layer (part of QuantQwen4)
	"nlp.QuantQwen4Mix":                      true, // hyper-connection (part of QuantQwen4)
	"nlp.QuantQwen4NGram":                    true, // n-gram sublayer (part of QuantQwen4)
	"nlp.Qwen4Config":                        true, // geometry read from GGUF metadata (shown in ExampleQuantQwen4)
	"nlp.Qwen4DecodeState":                   true, // opaque decode state (see ExampleQuantQwen4_DecodeStep)
	"nlp.Qwen4RowReads":                      true, // counters (shown in ExampleQuantQwen4_DecodeStep)
	"nlp.QuantMPTBlock":                      true, // quantized transformer block (part of QuantMPT)
	"nlp.QuantMambaLayer":                    true, // quantized SSM layer (part of QuantMamba)
	"nlp.QuantMambaMixer":                    true, // quantized SSM mixer sublayer (part of QuantMamba)
	"nlp.QuantMamba2Layer":                   true, // quantized SSM layer (part of QuantMamba2)
	"nlp.QuantMamba2Mixer":                   true, // quantized SSD mixer sublayer (part of QuantMamba2)
	"nlp.QuantMixtralBlock":                  true, // quantized transformer block (part of QuantMixtral)
	"nlp.QuantMoE":                           true, // quantized MoE sublayer (part of QuantMixtral)
	"nlp.QuantNemotronBlock":                 true, // quantized transformer block (part of QuantNemotron)
	"nlp.QuantOLMo2Block":                    true, // quantized transformer block (part of QuantOLMo2)
	"nlp.QuantStableLMBlock":                 true, // quantized transformer block (part of QuantStableLM)
	"nlp.QuantStarCoder2Block":               true, // quantized transformer block (part of QuantStarCoder2)
	"nlp.CohereCache":                        true, // Cohere decode state; needs a full model, covered by decode tests
	"nlp.DeepSeekV2Cache":                    true, // DeepSeekV2 decode state; needs a full model, covered by decode tests
	"nlp.DeepSeekV2LatentCache":              true, // DeepSeekV2 MLA latent decode state; needs a full model, covered by decode tests
	"nlp.FalconCache":                        true, // Falcon decode state; needs a full model, covered by decode tests
	"nlp.GPTNeoXCache":                       true, // GPTNeoX decode state; needs a full model, covered by decode tests
	"nlp.GemmaCache":                         true, // Gemma decode state; needs a full model, covered by decode tests
	"nlp.Gemma2Cache":                        true, // Gemma2 decode state; needs a full model, covered by decode tests
	"nlp.GraniteMoeCache":                    true, // GraniteMoe decode state; needs a full model, covered by decode tests
	"nlp.JambaDecodeState":                   true, // Jamba decode state (KV + SSM slots); covered by decode tests
	"nlp.MPTCache":                           true, // MPT decode state; needs a full model, covered by decode tests
	"nlp.MambaDecodeState":                   true, // Mamba decode state (conv+SSM slots); covered by decode tests
	"nlp.MambaLayerState":                    true, // per-layer slot of MambaDecodeState; covered by decode tests
	"nlp.Mamba2DecodeState":                  true, // Mamba2 decode state (conv+SSD slots); covered by decode tests
	"nlp.Mamba2LayerState":                   true, // per-layer slot of Mamba2DecodeState; covered by decode tests
	"nlp.MixtralCache":                       true, // Mixtral decode state; needs a full model, covered by decode tests
	"nlp.NemotronCache":                      true, // Nemotron decode state; needs a full model, covered by decode tests
	"nlp.OLMo2Cache":                         true, // OLMo2 decode state; needs a full model, covered by decode tests
	"nlp.OLMoECache":                         true, // OLMoE decode state; needs a full model, covered by decode tests
	"nlp.PhiCache":                           true, // Phi decode state; needs a full model, covered by decode tests
	"nlp.QuantDeepSeekV2Cache":               true, // QuantDeepSeekV2 decode state; needs a full model, covered by decode tests
	"nlp.Qwen2MoeCache":                      true, // Qwen2Moe decode state; needs a full model, covered by decode tests
	"nlp.RWKVDecodeState":                    true, // RWKV decode state (per-layer wkv/shift slots); covered by decode tests
	"nlp.StableLMCache":                      true, // StableLM decode state; needs a full model, covered by decode tests
	"nlp.StarCoder2Cache":                    true, // StarCoder2 decode state; needs a full model, covered by decode tests
	"nlp.T5DecoderCache":                     true, // T5 decoder decode state; needs a full model, covered by decode tests
	"nlp.JLensHTMLOption":                    true, // functional-option type (shown via WithJLensHTMLTitle etc.)
	"nlp.JSpaceOption":                       true, // functional-option type (shown via WithJSpaceControlDirections etc.)
	"nlp.QuantizeDeepSeekV2Option":           true, // functional-option type (shown via its With* setters)
	"nlp.SPMOption":                          true, // functional-option type (shown via its With* setters)
	"nlp.JSpaceComponent":                    true, // plain result record inside JSpaceDecomposition
	"nlp.JSpaceDecomposition":                true, // plain result record returned by JSpaceDecompose
	"nlp.EOSReporter":                        true, // optional model capability interface (EOS token discovery)
	"nlp.StopTokener":                        true, // optional model capability interface (stop-token discovery)
	"nlp.SpecialVocab":                       true, // tokenizer capability interface (control-token classification)
	"nn.Layer":                               true, // interface (Linear/Sequential are the impls)
	"nn.Optimizer":                           true, // interface (SGD/Adam/Lion are the impls)
	"nn.Activation":                          true, // built via ReLU()/GELU()/…, shown in ExampleSequential
	"nn.KANOption":                           true, // functional-option type (shown via WithKANGridSize/SplineOrder/GridRange)
	"nn.PattentionOption":                    true, // functional-option type (shown via WithPattentionDtype/WithPattentionUncoupledNorm)
	"nn.SigmoidAttentionOption":              true, // functional-option type (shown via WithSigmoidAttnCausal etc.)
	"nn.SelectiveAttentionOption":            true, // functional-option type (shown via WithSelectionDisabled)
	"nn.MultiTokenAttentionOption":           true, // functional-option type (shown via WithMTAKeyQueryKernel/WithMTAHeadKernel/WithMTABidirectional)
	"nn.StickBreakingAttentionOption":        true, // functional-option type (shown via WithStickBreakingBias)
	"nn.CoPEAttentionOption":                 true, // functional-option type (shown via WithCoPEMaxPos/WithCoPEGatesOne)
	"nn.PEEROption":                          true, // functional-option type (shown via WithPEERSubKeyTopK/WithPEERHeads/WithPEERQueryDim)
	"nn.MLSTMOption":                         true, // functional-option type (shown via WithMLSTMHeads/WithMLSTMExpForget)
	"nn.RGLRUOption":                         true, // functional-option type (shown via WithRGLRUSeed)
	"nn.AarenOption":                         true, // functional-option type (shown via WithAarenHeads/WithAarenSeed/WithAarenBidirectional)
	"nn.HGRNOption":                          true, // functional-option type (shown via WithHGRNLowerBound/WithHGRNOutputGate/WithHGRNSeed)
	"nn.SetTransformerOption":                true, // functional-option type (shown via WithSetTransformerFeedForward)
	"nn.SetTransformerEncoderOption":         true, // functional-option type (shown via WithSetTransformerDepth/Inducing/Seeds)
	"nn.HopfieldOption":                      true, // functional-option type (shown via WithHopfieldBeta/Steps/Patterns)
	"nn.MemorizingAttentionOption":           true, // functional-option type (shown via WithMemorizingTopK/MemorySize/LocalWindow)
	"nn.MemMemory":                           true, // external (K,V) memory bank of MemorizingAttention (no standalone ctor; exercised via ExampleMemorizingAttention)
	"nn.LinformerAttentionOption":            true, // functional-option type (shown via WithLinformerHeads/WithLinformerShareKV/WithLinformerSeed)
	"nn.NystromAttentionOption":              true, // functional-option type (shown via WithNystromHeads/WithNystromPinvIters/WithNystromSeed)
	"nn.PrefOption":                          true, // functional-option type (shown via Beta/ReferencePoint)
	"nn.GRPOOption":                          true, // functional-option type (shown via WithKLBeta)
	"nn.GSPOOption":                          true, // functional-option type (shown via WithGSPOClipEpsilon)
	"nn.LionOption":                          true, // functional-option type (shown via WithLionBetas)
	"nn.LAMBOption":                          true, // functional-option type (shown via WithLAMBBetas)
	"nn.AdapterOption":                       true, // functional-option type (shown via AdapterActivation)
	"nn.SpectralNormOption":                  true, // functional-option type (shown via WithSpectralNormIters)
	"nn.GrokfastOption":                      true, // functional-option type (shown via WithGrokfastLambda/Alpha)
	"nn.GrokfastMAOption":                    true, // functional-option type (shown via WithGrokfastMA*)
	"nn.NGPTOption":                          true, // functional-option type (shown via WithNGPTCausal/WithNGPTEps)
	"nn.FoXOption":                           true, // functional-option type (shown via WithFoXEps)
	"nn.HymbaOption":                         true, // functional-option type (shown via WithHymbaMetaTokens)
	"nn.GatedAttentionOption":                true, // functional-option type (shown via WithGatedAttentionHeadwiseGate)
	"nn.BitLinearOption":                     true, // functional-option type (shown via WithBitLinear8BitAct etc.)
	"nn.MixtureOfRecursionsOption":           true, // functional-option type (shown via WithMoRCapacities)
	"nn.RecursionBlock":                      true, // interface; nn.Linear is the impl shown in ExampleMixtureOfRecursions
	"nn.APOLLOOption":                        true, // functional-option type (shown via WithAPOLLORank/WithAPOLLOMini)
	"nn.TitansOption":                        true, // functional-option type (shown via WithTitansLinearMemory/WithTitansPersistentTokens)
	"nn.ShampooOption":                       true, // functional-option type (shown via WithShampooEps)
	"nn.GPTQOption":                          true, // functional-option type (shown via WithGPTQDamp)
	"nn.SparseGPTOption":                     true, // functional-option type (shown via WithSparseGPTDamp/Block)
	"nn.HQQOption":                           true, // functional-option type (shown via WithHQQLpNorm/Iters)
	"nn.AWQOption":                           true, // functional-option type (shown via WithAWQAlpha/Grid)
	"nn.SOAPOption":                          true, // functional-option type (shown via WithSOAPBetas/Eps/Freq)
	"nn.MoDSelection":                        true, // opaque routing handle from MixtureOfDepths.Route (shown via ExampleMixtureOfDepths)
	"nn.MuonOption":                          true, // functional-option type (shown via WithMuonMomentum)
	"nn.HyperConnectionOption":               true, // functional-option type (shown via WithSinkhornIters)
	"nn.HCMode":                              true, // enum (HCNone/HCDoublyStochastic, shown in ExampleHyperConnection)
	"nn.AdafactorOption":                     true, // functional-option type (shown via WithAdafactor*)
	"nn.GaLoreOption":                        true, // functional-option type (shown via WithGaLore*)
	"nn.SophiaOption":                        true, // functional-option type (shown via WithSophia*)
	"nn.AdEMAMixOption":                      true, // functional-option type (shown via WithAdEMAMix*)
	"nn.CautiousAdamWOption":                 true, // functional-option type (shown via WithCautious*)
	"nn.SAMOption":                           true, // functional-option type (shown via WithSAM*)
	"nn.ReMoEOption":                         true, // functional-option type (shown via WithReMoELambda/WithReMoEAdaptRate)
	"nn.MiniLMOption":                        true, // functional-option type (shown via WithMiniLMRelations)
	"nn.AQLMOption":                          true, // functional-option type (shown via WithAQLMCodebooks etc. in ExampleEncodeAQLM)
	"nn.SpinOption":                          true, // functional-option type (shown via WithSpinSeed)
	"nn.MARSOption":                          true, // functional-option type (shown via WithMARSGamma etc.)
	"nn.PSGDKronOption":                      true, // functional-option type (shown via WithPSGDKron*)
	"nn.SoftpickAttentionOption":             true, // functional-option type (shown via WithSoftpickCausal)
	"nn.MixupOption":                         true, // functional-option type (shown via WithMixupLambda in ExampleMixup)
	"nn.CutMixOption":                        true, // functional-option type (shown via WithCutMixLambda)
	"nn.QGaLoreOption":                       true, // functional-option type (shown via WithQGaLore*)
	"nn.SimCSEOption":                        true, // functional-option type (shown via WithSimCSETemperature etc.)
	"nn.Matryoshka2DOption":                  true, // functional-option type (shown via WithMatryoshka2DLayerWeights/DimWeights)
	"nn.DAPOOption":                          true, // functional-option type (shown via WithDAPOClipHigh)
	"nn.CoordTable":                          true, // plain result record returned by CoordCheck.Run; shown in ExampleCoordCheck
	"autograd.CheckpointFunc":                true, // callback-signature type (shown via ExampleCheckpoint)
	"nn.ScheduleFreeOption":                  true, // functional-option type (shown via WithScheduleFree*)
	"nn.DAdaptAdamOption":                    true, // functional-option type (shown via WithDAdapt*)
	"nn.ProdigyOption":                       true, // functional-option type (shown via WithProdigy*)
	"nn.AdamMiniOption":                      true, // functional-option type (shown via WithAdamMini*)
	"nn.TPAOption":                           true, // functional-option type (shown via WithTPARanks/WithTPARoPE)
	"nn.LookaheadOption":                     true, // functional-option type (shown via WithLookahead*)
	"nn.CEOption":                            true, // functional-option type (shown via the cross-entropy With* setters)
	"nn.TruncNormalOption":                   true, // functional-option type (shown via WithTruncMean/WithTruncStd/WithTruncBounds)
	"nn.OrthogonalOption":                    true, // functional-option type (shown via WithOrthogonalGain)
	"nn.ParamGroupsOption":                   true, // functional-option type (shown via WithParamGroupsExpected in ExampleParamGroups)
	"nn.StepLROption":                        true, // functional-option type (shown via WithStepLRGamma in ExampleLRScheduler_state)
	"nn.CosineOption":                        true, // functional-option type (shown via WithCosineWarmup/WithCosineMinLR in ExampleLRScheduler)
	"nn.PlateauOption":                       true, // functional-option type (shown via WithPlateauFactor/Patience/MinLR in ExampleReduceLROnPlateau)
	"nn.PlateauMode":                         true, // metric-direction enum (PlateauMin/PlateauMax, shown in ExampleReduceLROnPlateau)
	"nn.LossScaler":                          true, // mixed-precision helper; shown in the AMP training tests
	"nn.MixedPrecision":                      true, // mixed-precision helper; shown in the AMP training tests
	"format/gguf.QuantType":                  true, // enum; shown via QMatMul usage
	"format/gguf.File":                       true, // returned by ReadFile, shown in ExampleReadFile
	"format/gguf.RawFile":                    true, // returned by ReadRaw, shown in ExampleReadRaw
	"format/gguf.QuantTensor":                true, // a still-quantized tensor from ReadRaw, shown in ExampleReadRaw
	"rl.Env":                                 true, // interface (Chain is the example impl)
	"rl.Reinforce":                           true, // policy-gradient agent; convergence shown in rl tests
	"rl.PPOOption":                           true, // functional-option type (shown via WithPPOClip/WithPPOEpochs etc.)
	"rl.A2COption":                           true, // functional-option type (shown via WithA2CLambda/WithA2CEntropyCoef etc.)
	"rl.TabularOption":                       true, // functional-option type (shown via WithStateIndexFunc/WithNumStates/WithEpsilonDecay)
	"rl.ContinuousEnv":                       true, // interface (PointMass is the example impl)
	"rl.DDPGOption":                          true, // functional-option type (shown via WithDDPGHidden/WithDDPGActorLR etc.)
	"rl.SACOption":                           true, // functional-option type (shown via WithSACHidden/WithSACLR etc.)

	"backend.ResidentQuantMatMulGrouper": true, // optional capability exercised through grouped projections

}

func moduleRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found walking up from cwd")
		}
		dir = parent
	}
}

// recvTypeName returns the (exported?) receiver type name of a method decl.
func recvTypeName(fd *ast.FuncDecl) (string, bool) {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return "", false
	}
	expr := fd.Recv.List[0].Type
	if star, ok := expr.(*ast.StarExpr); ok {
		expr = star.X
	}
	if id, ok := expr.(*ast.Ident); ok {
		return id.Name, true
	}
	return "", false
}

// exported names of a value/type spec plus whether the decl (block or spec) has a
// doc comment.
func specSymbols(gd *ast.GenDecl) []struct {
	name   string
	hasDoc bool
} {
	var out []struct {
		name   string
		hasDoc bool
	}
	blockDoc := gd.Doc != nil
	for _, s := range gd.Specs {
		switch sp := s.(type) {
		case *ast.TypeSpec:
			if sp.Name.IsExported() {
				out = append(out, struct {
					name   string
					hasDoc bool
				}{sp.Name.Name, blockDoc || sp.Doc != nil || sp.Comment != nil})
			}
		case *ast.ValueSpec:
			doc := blockDoc || sp.Doc != nil || sp.Comment != nil
			for _, n := range sp.Names {
				if n.IsExported() {
					out = append(out, struct {
						name   string
						hasDoc bool
					}{n.Name, doc})
				}
			}
		}
	}
	return out
}

// Walk tagged and untagged Go source within this module. Like the go command,
// skip nested modules and dot- and underscore-prefixed subdirectories.
func walkSourceFiles(root string, visit func(path string) error) error {
	return filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			name := d.Name()
			if path != root && (strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_") || name == "testdata" || name == "docs") {
				return filepath.SkipDir
			}
			if path != root {
				info, err := os.Stat(filepath.Join(path, "go.mod"))
				if err == nil && info.Mode().IsRegular() {
					return filepath.SkipDir
				}
				if err != nil && !os.IsNotExist(err) {
					return err
				}
			}
			return nil
		}
		if strings.HasSuffix(path, ".go") {
			return visit(path)
		}
		return nil
	})
}

func TestSourceWalkExcludesNestedToolWorktrees(t *testing.T) {
	root := filepath.Join(t.TempDir(), ".checkout")
	for _, name := range []string{
		"go.mod", "backend/cpu/impl_arm64.go", "pkg/api_test.go", "pkg/README.md",
		"bench/local/go.mod", "bench/local/main.go", "bench/local/sub/other.go",
		".spectackle/wt/old/pkg.go", ".claude/worktrees/old/pkg.go",
		"_scratch/foo.go", "testdata/old.go", "docs/example.go",
	} {
		path := filepath.Join(root, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("package sample\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var files []string
	err := walkSourceFiles(root, func(path string) error {
		rel, err := filepath.Rel(root, path)
		files = append(files, filepath.ToSlash(rel))
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(files, ","); got != "backend/cpu/impl_arm64.go,pkg/api_test.go" {
		t.Fatalf("walked %q", got)
	}
}

// TestPublicAPIDocumentedWithExamples fails if any exported symbol in a public
// package lacks a doc comment, or any user-facing package ships no Example.
func TestPublicAPIDocumentedWithExamples(t *testing.T) {
	root := moduleRoot(t)

	// collect package dirs (relative) that hold non-test .go files
	pkgDirs := map[string]bool{}
	err := walkSourceFiles(root, func(path string) error {
		rel, _ := filepath.Rel(root, filepath.Dir(path))
		pkgDirs[filepath.ToSlash(rel)] = true
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	var missingDoc, missingExample, missingTypeExample, missingMethodExample []string
	fset := token.NewFileSet()
	dirs := make([]string, 0, len(pkgDirs))
	for d := range pkgDirs {
		dirs = append(dirs, d)
	}
	sort.Strings(dirs)

	for _, rel := range dirs {
		if strings.HasPrefix(rel, "internal") && rel != "internal/apicheck" {
			// internal packages: not public API — skip entirely
			continue
		}
		if implPkg(rel) {
			// backend implementation subpackages are activated by blank import and
			// registered via init; users go through backend.Default(), never these
			// types directly — not part of the public API surface.
			continue
		}
		abs := filepath.Join(root, rel)
		pkgs, perr := parser.ParseDir(fset, abs, nil, parser.ParseComments)
		if perr != nil {
			t.Fatalf("parse %s: %v", rel, perr)
		}

		exportedSyms := 0 // funcs + types exported (user-facing surface)
		hasExample := false
		var typeNames []string
		exampleIdents := map[string]bool{}    // identifiers appearing in Example bodies
		exampleCalls := map[string]bool{}     // method names CALLED via selector in Example bodies (§C13 per-method rule)
		methodOwners := map[string][]string{} // exported type → its exported methods
		for _, pkg := range pkgs {
			for name, file := range pkg.Files {
				isTest := strings.HasSuffix(name, "_test.go")
				for _, decl := range file.Decls {
					switch dd := decl.(type) {
					case *ast.FuncDecl:
						if isTest {
							if dd.Recv == nil && strings.HasPrefix(dd.Name.Name, "Example") {
								hasExample = true
								ast.Inspect(dd.Body, func(n ast.Node) bool {
									if id, ok := n.(*ast.Ident); ok {
										exampleIdents[id.Name] = true
									}
									if call, ok := n.(*ast.CallExpr); ok {
										if sel, ok := call.Fun.(*ast.SelectorExpr); ok {
											exampleCalls[sel.Sel.Name] = true
										}
									}
									return true
								})
								// ExampleType_Method → credit "Type.Method" directly
								if rest := strings.TrimPrefix(dd.Name.Name, "Example"); rest != "" {
									if i := strings.IndexByte(rest, '_'); i > 0 && i+1 < len(rest) {
										exampleCalls[rest[i+1:]] = true
									}
								}
								// ExampleType / ExampleType_Method → credit "Type"
								if rest := strings.TrimPrefix(dd.Name.Name, "Example"); rest != "" && rest[0] != '_' {
									if i := strings.IndexByte(rest, '_'); i >= 0 {
										rest = rest[:i]
									}
									exampleIdents[rest] = true
								}
							}
							continue
						}
						if !dd.Name.IsExported() {
							continue
						}
						// method: only require doc if receiver type is exported
						if rn, ok := recvTypeName(dd); ok {
							if ast.IsExported(rn) {
								methodOwners[rn] = append(methodOwners[rn], dd.Name.Name)
							}
							if !ast.IsExported(rn) {
								continue
							}
							if dd.Doc == nil {
								missingDoc = append(missingDoc, rel+": ("+rn+")."+dd.Name.Name)
							}
							continue
						}
						exportedSyms++
						if dd.Doc == nil {
							missingDoc = append(missingDoc, rel+": func "+dd.Name.Name)
						}
					case *ast.GenDecl:
						if isTest {
							continue
						}
						for _, s := range specSymbols(dd) {
							if dd.Tok == token.TYPE {
								exportedSyms++
								typeNames = append(typeNames, s.name)
							}
							if !s.hasDoc {
								missingDoc = append(missingDoc, rel+": "+s.name)
							}
						}
						// every exported struct FIELD is public-facing API too and
						// needs its own doc/inline comment (§C13 — "docs for everything
						// public facing"). Enforced per named exported field.
						for _, spec := range dd.Specs {
							ts, ok := spec.(*ast.TypeSpec)
							if !ok || !ts.Name.IsExported() {
								continue
							}
							st, ok := ts.Type.(*ast.StructType)
							if !ok {
								continue
							}
							for _, fld := range st.Fields.List {
								for _, nm := range fld.Names {
									if nm.IsExported() && fld.Doc == nil && fld.Comment == nil {
										missingDoc = append(missingDoc, rel+": "+ts.Name.Name+"."+nm.Name+" (field)")
									}
								}
							}
						}
					}
				}
			}
		}
		if exportedSyms > 0 && !hasExample && !exampleExempt[rel] {
			missingExample = append(missingExample, rel)
		}
		// per-type example coverage (§C13/§V19): every exported user-facing type
		// should carry a runnable Example (Go's ExampleType / ExampleType_Method
		// convention) so even simple methods are shown in use — unless the type is
		// on the "not meaningfully exampled" allowlist ("where meaningful").
		if !exampleExempt[rel] {
			for _, tn := range typeNames {
				if typeExampleExempt[rel+"."+tn] {
					continue
				}
				// op-parameter structs (backend.*Attrs, ADR-0014): tiny typed
				// parameter bags for a specific op, the same "not meaningfully
				// exampled on their own" category as backend.Attrs — they are shown
				// via the op's own Example (e.g. AttnAttrs in the attention examples),
				// not a standalone one. Category rule so new ops need no allowlist edit.
				if rel == "backend" && strings.HasSuffix(tn, "Attrs") {
					continue
				}
				// covered if the type name OR its New<Type> constructor appears in a
				// runnable Example body (types are usually built via a constructor,
				// so the bare type name rarely appears).
				if !exampleIdents[tn] && !exampleIdents["New"+tn] {
					missingTypeExample = append(missingTypeExample, rel+"."+tn)
				}
			}
		}
		// per-METHOD example coverage (§C13/§V19 class (d), user feedback 2026-07-13):
		// every exported method on a user-facing type must be exercised in a
		// runnable Example — credited when the method name is CALLED via a selector
		// in any Example body or a dedicated ExampleType_Method exists. Always-on
		// since the §T569 sweep (74 methods covered across 8 packages).
		if !exampleExempt[rel] {
			for _, tn := range typeNames {
				if typeExampleExempt[rel+"."+tn] {
					continue
				}
				if rel == "backend" && strings.HasSuffix(tn, "Attrs") {
					continue
				}
				for _, mn := range methodOwners[tn] {
					if exampleCalls[mn] {
						continue
					}
					if methodExampleExempt[rel+"."+tn+"."+mn] {
						continue
					}
					missingMethodExample = append(missingMethodExample, rel+"."+tn+"."+mn)
				}
			}
		}
	}

	sort.Strings(missingDoc)
	if len(missingDoc) > 0 {
		t.Errorf("undocumented exported symbols (%d) — every public API symbol needs a godoc comment (§V19):\n  %s",
			len(missingDoc), strings.Join(missingDoc, "\n  "))
	}
	if len(missingExample) > 0 {
		t.Errorf("public packages without a runnable Example (%d) — every user-facing package needs one (§V19):\n  %s",
			len(missingExample), strings.Join(missingExample, "\n  "))
	}
	sort.Strings(missingMethodExample)
	if len(missingMethodExample) > 0 {
		t.Errorf("exported methods not exercised in any runnable Example (%d) — every method needs one where meaningful (§C13/§V19 class (d)); call it in an Example or allowlist in methodExampleExempt:\n  %s",
			len(missingMethodExample), strings.Join(missingMethodExample, "\n  "))
	}
	sort.Strings(missingTypeExample)
	if len(missingTypeExample) > 0 {
		t.Errorf("exported types without a runnable Example (%d) — even simple types/methods need one where meaningful (§C13/§V19); add ExampleType or allowlist in typeExampleExempt:\n  %s",
			len(missingTypeExample), strings.Join(missingTypeExample, "\n  "))
	}
}

// implPkg reports whether rel is a backend implementation subpackage (registered
// via blank import, not called directly), which is exempt from the public-API gate.
func implPkg(rel string) bool {
	switch rel {
	case "backend/ref", "backend/cpu", "backend/cuda", "backend/metal", "backend/vulkan", "backend/npu":
		return true
	}
	return false
}

// TestPackageDocsCarryLaymanAndFurtherReading (§T595, §C18): every PUBLIC package's
// package doc must contain BOTH depth levels beyond the professional prose — a
// layman paragraph (the "In plain terms" convention) and a "Further reading"
// pointer. Internal packages, backend implementations and the root registration
// shims are exempt (§C13). This makes the C18 further-reading rule and the C10
// dual-audience rule mechanical at package granularity.
func TestPackageDocsCarryLaymanAndFurtherReading(t *testing.T) {
	root := moduleRoot(t)
	pkgDirs := map[string]bool{}
	err := walkSourceFiles(root, func(path string) error {
		if !strings.HasSuffix(path, "_test.go") {
			rel, _ := filepath.Rel(root, filepath.Dir(path))
			pkgDirs[filepath.ToSlash(rel)] = true
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	var missing []string
	dirs := make([]string, 0, len(pkgDirs))
	for d := range pkgDirs {
		dirs = append(dirs, d)
	}
	sort.Strings(dirs)
	for _, rel := range dirs {
		if rel == "." || strings.HasPrefix(rel, "internal") ||
			strings.Contains(rel, "/internal/") || strings.HasSuffix(rel, "/internal") ||
			implPkg(rel) {
			continue // internal packages (incl. nested, e.g. backend/cpu/internal/accel) are not user-facing
		}
		pkgs, perr := parser.ParseDir(fset, filepath.Join(root, rel), nil, parser.ParseComments)
		if perr != nil {
			t.Fatalf("parse %s: %v", rel, perr)
		}
		var doc strings.Builder // union over every file's package comment
		for name, pkg := range pkgs {
			if strings.HasSuffix(name, "_test") {
				continue
			}
			for _, f := range pkg.Files {
				if f.Doc != nil {
					doc.WriteString(f.Doc.Text())
					doc.WriteByte('\n')
				}
			}
		}
		var lacks []string
		if !strings.Contains(doc.String(), "In plain terms") {
			lacks = append(lacks, `layman paragraph ("In plain terms")`)
		}
		if !strings.Contains(doc.String(), "Further reading") {
			lacks = append(lacks, `"Further reading" pointer`)
		}
		if len(lacks) > 0 {
			missing = append(missing, rel+": "+strings.Join(lacks, " and "))
		}
	}
	if len(missing) > 0 {
		t.Errorf("package docs missing depth levels (§T595/§C18) — every public package doc needs professional prose, an \"In plain terms\" paragraph and a \"Further reading\" pointer:\n  %s",
			strings.Join(missing, "\n  "))
	}
}
