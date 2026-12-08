package nn

import (
	"fmt"
	"math"
)

// GatedDeltaState holds the recurrent float32 memory of one gated delta
// attention head. Each independent sequence and value head needs its own state.
// Do not copy a state or call its methods concurrently.
type GatedDeltaState struct {
	keys, values int
	memory       []float32
	started      bool
}

// NewGatedDeltaState creates an empty valueWidth by keyWidth memory.
func NewGatedDeltaState(keyWidth, valueWidth int) (*GatedDeltaState, error) {
	if keyWidth <= 0 || valueWidth <= 0 || keyWidth > math.MaxInt/4/valueWidth {
		return nil, fmt.Errorf("nn: invalid gated delta state dimensions %d by %d", valueWidth, keyWidth)
	}
	return &GatedDeltaState{keys: keyWidth, values: valueWidth, memory: make([]float32, keyWidth*valueWidth)}, nil
}

// Reset starts a new sequence, reusing the allocated memory. The first step
// overwrites every cell before it reads any previous state.
func (s *GatedDeltaState) Reset() { s.started = false }

// Step applies one decay and delta update and writes the resulting projection
// into dst. Query and key have keyWidth elements and use the caller's scaling
// and normalization. Value and dst have valueWidth elements. The destination
// must not overlap any input. Decay and beta are the activated scalar gates.
func (s *GatedDeltaState) Step(dst, query, key, value []float32, decay, beta float32) error {
	if s == nil || s.keys == 0 || len(dst) != s.values || len(value) != s.values || len(query) != s.keys || len(key) != s.keys {
		return fmt.Errorf("nn: gated delta step dimensions do not match state")
	}
	s.step(dst, query, key, value, decay, beta)
	return nil
}

func (s *GatedDeltaState) step(dst, query, key, value []float32, decay, beta float32) {
	if !s.started {
		for j, v := range value {
			row := s.memory[j*s.keys : (j+1)*s.keys]
			delta := beta * v
			var out float32
			for i, k := range key {
				row[i] = delta * k
				out += row[i] * query[i]
			}
			dst[j] = out
		}
		s.started = true
		return
	}
	first := gatedDeltaStepVector(s.memory, dst, query, key, value, decay, beta)
	for j := first; j < len(value); j++ {
		v := value[j]
		row := s.memory[j*s.keys : (j+1)*s.keys]
		var prediction float32
		for i, k := range key {
			row[i] *= decay
			prediction += row[i] * k
		}
		delta := beta * (v - prediction)
		var out float32
		for i, k := range key {
			row[i] += delta * k
			out += row[i] * query[i]
		}
		dst[j] = out
	}
}
