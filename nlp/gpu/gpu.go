package gpu

import (
	"errors"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

// ErrNoBackend reports that none of the preferred, registered backends supports GPU decoding.
var ErrNoBackend = errors.New("nlp/gpu: no preferred GPU decoder available")

// preferredDriver follows the application's backend preference order, skipping
// backends that cannot record a complete resident decode.
func preferredDriver() (gpudecode.RecorderFactory, error) {
	for _, name := range backend.Preference() {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		if driver, ok := be.(gpudecode.RecorderFactory); ok {
			return driver, nil
		}
	}
	return nil, ErrNoBackend
}

func recorderOps(driver gpudecode.RecorderFactory) backendOps {
	return backendOps{
		name:          string(driver.Name()),
		newBuffer:     driver.NewDecodeBuffer,
		newRecorder:   driver.NewDecodeRecorder,
		uploadQWeight: driver.UploadDecodeWeight,
	}
}

// New uploads a Llama model to the first registered GPU decoder in
// [backend.Preference] order. The caller must release the decoder after use.
func New(m *nlp.Llama) (*Decoder, error) {
	driver, err := preferredDriver()
	if err != nil {
		return nil, err
	}
	if dev, ok := driver.(gpudecode.MetalFactory); ok {
		return newDecoder(m, newMetalDecoderOps(dev))
	}
	return newDecoder(m, recorderOps(driver))
}

// NewGPT prepares a GPU-resident GPT decoder using the same backend selection as [New].
func NewGPT(m *nlp.GPT) (*GPTDecoder, error) {
	driver, err := preferredDriver()
	if err != nil {
		return nil, err
	}
	if dev, ok := driver.(gpudecode.MetalFactory); ok {
		return newGPTDecoder(m, newMetalGPTOps(dev))
	}
	return newGPTDecoder(m, recorderOps(driver))
}

// NewQuant prepares a resident quantized Llama decoder using the same backend
// selection as [New]. Weights are uploaded once and reused across decode steps.
func NewQuant(m *nlp.QuantLlama) (*Decoder, error) {
	driver, err := preferredDriver()
	if err != nil {
		return nil, err
	}
	if dev, ok := driver.(gpudecode.MetalFactory); ok {
		return newQuantWithMetalFactory(m, denseMetalKV(m.Config), true, dev)
	}
	ops := recorderOps(driver)
	if fused, ok := driver.(interface{ SupportsPackedSwiGLU() bool }); ok {
		ops.fusedGateUp = fused.SupportsPackedSwiGLU()
	}
	return newQuantDecoder(m, ops)
}
