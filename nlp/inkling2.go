package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/nlp/internal/inkling2"
	"github.com/jxsl13/goai/tensor"
)

type quantInkling2 struct{ *inkling2.Model }

func loadQuantInkling2(raw *gguf.RawFileHandle) (*quantInkling2, error) {
	model, err := inkling2.Load(raw)
	if err != nil {
		return nil, err
	}
	return &quantInkling2{model}, nil
}

type inkling2Decode struct {
	position    int
	states      []inkling2State
	logits      []float64
	routerOrder []int
}

type inkling2State struct {
	key, value []uint16
	conv       [4][]float32
}

func inkling2Project(weight inkling2.Projection, x []float32) ([]float32, error) {
	out, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, len(x)}, x), weight.Data, gguf.QuantType(weight.GGType), weight.Shape[0], weight.Shape[1])
	if err != nil {
		return nil, err
	}
	return out.Storage().F32(), nil
}

func inkling2Dot(x, y []float32) float32 {
	var sum float64
	for i, v := range x {
		sum += float64(v) * float64(y[i])
	}
	return float32(sum)
}

// The states in blocks have already been normalized. Mix gives the current
// residual the same normalization, then computes one output per learned query.
func inkling2Mix(blocks [][]float32, current, queries []float32) [][]float32 {
	width := len(current)
	cur := make([]float32, width)
	rmsNormUnitInto(cur, current, 1e-6)
	out := make([][]float32, len(queries)/width)
	if len(blocks) == 0 {
		for i := range out {
			out[i] = slices.Clone(cur)
		}
		return out
	}
	weights := make([]float32, len(blocks)+1)
	scale := float32(1 / math.Sqrt(float64(width)))
	for i := range out {
		q := queries[i*width:][:width]
		peak := inkling2Dot(cur, q) * scale
		weights[len(blocks)] = peak
		for j, state := range slices.Backward(blocks) {
			score := inkling2Dot(state, q) * scale
			weights[len(blocks)-1-j] = score
			peak = max(peak, score)
		}
		var mass float32
		for j, s := range weights {
			weights[j] = float32(math.Exp(float64(s - peak)))
			mass += weights[j]
		}
		mixed := make([]float32, width)
		for j, state := range slices.Backward(blocks) {
			w := weights[len(blocks)-1-j] / mass
			for k, v := range state {
				mixed[k] += v * w
			}
		}
		w := weights[len(blocks)] / mass
		for j, v := range cur {
			mixed[j] += v * w
		}
		out[i] = mixed
	}
	return out
}

func inkling2Apply(c inkling2.Control, current, message []float32) error {
	width := len(current)
	inputs := make([]float32, 2*width)
	rmsNormUnitInto(inputs[:width], current, 1e-6)
	rmsNormUnitInto(inputs[width:], message, 1e-6)
	rank, err := inkling2Project(c.Down, inputs)
	if err != nil {
		return err
	}
	gain, err := inkling2Project(c.Gain, rank)
	if err != nil {
		return err
	}
	forget, err := inkling2Project(c.Forget, rank)
	if err != nil {
		return err
	}
	for i, v := range current {
		f := float32(math.Tanh(float64(forget[i])))
		g := float32(math.Tanh(float64(gain[i])))
		current[i] = (v - f*v) + g*message[i]
	}
	return nil
}

// Static coefficients are in chronological order. Dynamic coefficients are
// indexed by lag, starting with the current input. History stores raw inputs.
func inkling2Conv(history *[]float32, raw, weights, dynamic []float32, pos, taps, heads int) []float32 {
	width := len(raw)
	if *history == nil {
		*history = make([]float32, (taps-1)*width)
	}
	out := make([]float32, width)
	current := *history
	factor := taps + 1
	if len(dynamic) != 0 {
		factor += taps
	}
	scale := float32(1 / math.Sqrt(float64(factor)))
	for i, v := range raw {
		out[i] = weights[i*taps+taps-1] * v
	}
	for lag := min(taps-1, pos); lag >= 1; lag-- {
		past := current[((pos-lag)%(taps-1))*width:][:width]
		for i, v := range past {
			out[i] += v * weights[i*taps+taps-1-lag]
		}
	}
	if len(dynamic) != 0 {
		headWidth := width / heads
		for i, v := range raw {
			out[i] += v * dynamic[(i/headWidth)*taps]
		}
		for lag := 1; lag <= min(taps-1, pos); lag++ {
			past := current[((pos-lag)%(taps-1))*width:][:width]
			for i, v := range past {
				out[i] += v * dynamic[(i/headWidth)*taps+lag]
			}
		}
	}
	for i, v := range raw {
		out[i] = (out[i] + v) * scale
	}
	copy(current[(pos%(taps-1))*width:], raw)
	return out
}

func inkling2Clip(values, gain []float32, width int, limit float32) {
	for index := 0; index < len(values); index += width {
		v := values[index:][:width]
		if gain != nil {
			for i := range v {
				v[i] *= gain[index+i]
			}
		}
		scale := min(1, limit/float32(math.Sqrt(float64(inkling2Dot(v, v)))))
		for i := range v {
			v[i] *= scale
		}
	}
}

func inkling2StoreKV(cache *[]uint16, pos, window int, row []float32) {
	width := len(row)
	index := (pos % window) * width
	if index == len(*cache) {
		*cache = slices.Grow(*cache, width)[:index+width]
	}
	packed := tensor.WrapFloat32(tensor.Shape{width}, row).Cast(tensor.F16)
	copy((*cache)[index:], packed.Storage().U16())
}

func inkling2Attention(s *inkling2State, c inkling2.Layout, l inkling2.LayerLayout, q, k, v, r, bias, sink []float32, pos int) []float32 {
	window := c.Context
	if l.Window > 0 {
		window = min(l.Window, window)
	}
	inkling2StoreKV(&s.key, pos, window, k)
	inkling2StoreKV(&s.value, pos, window, v)
	first := max(0, pos-window+1)
	out := make([]float32, len(q))
	scores := make([]float32, pos-first+1)
	kvWidth := l.KVHeads * l.HeadDim
	scale := float32(1 / math.Sqrt(float64(l.HeadDim)))
	biasScores := make([]float32, min(l.RelativeRows, len(scores)))
	for h := range l.Heads {
		qHead := q[h*l.HeadDim:][:l.HeadDim]
		rHead := r[h*c.RelativeDim:][:c.RelativeDim]
		kvStart := h / (l.Heads / l.KVHeads) * l.HeadDim
		for d := range biasScores {
			biasScores[d] = inkling2Dot(rHead, bias[d*c.RelativeDim:][:c.RelativeDim])
		}
		peak := sink[h]
		for i := range scores {
			at := ((first+i)%window)*kvWidth + kvStart
			keys := s.key[at:][:l.HeadDim]
			var dot float32
			for j, k := range keys {
				dot += qHead[j] * half.WidenF16(k)
			}
			score := dot * scale
			if distance := pos - first - i; distance < len(biasScores) {
				score += biasScores[distance]
			}
			scores[i] = score
			peak = max(peak, score)
		}
		head := out[h*l.HeadDim:][:l.HeadDim]
		mass := float32(math.Exp(float64(sink[h] - peak)))
		for i, score := range scores {
			weight := float32(math.Exp(float64(score - peak)))
			mass += weight
			at := ((first+i)%window)*kvWidth + kvStart
			for j, v := range s.value[at:][:l.HeadDim] {
				head[j] += weight * half.WidenF16(v)
			}
		}
		for j := range head {
			head[j] /= mass
		}
	}
	return out
}

func inkling2LayerAttention(l *inkling2.Layer, s *inkling2State, c inkling2.Layout, a inkling2.LayerLayout, inputs [3][]float32, pos int) ([]float32, error) {
	q, err := inkling2Project(l.Q, inputs[0])
	if err != nil {
		return nil, err
	}
	k, err := inkling2Project(l.K, inputs[1])
	if err != nil {
		return nil, err
	}
	v, err := inkling2Project(l.V, inputs[2])
	if err != nil {
		return nil, err
	}
	var kTaps, vTaps []float32
	if a.Window == 0 {
		kTaps, err = inkling2Project(l.KTaps, inputs[1])
		if err != nil {
			return nil, err
		}
		vTaps, err = inkling2Project(l.VTaps, inputs[2])
		if err != nil {
			return nil, err
		}
	}
	k = inkling2Conv(&s.conv[0], k, l.KConv, kTaps, pos, c.ConvTaps, a.KVHeads)
	v = inkling2Conv(&s.conv[1], v, l.VConv, vTaps, pos, c.ConvTaps, a.KVHeads)
	r, err := inkling2Project(l.Relative, inputs[0])
	if err != nil {
		return nil, err
	}
	inkling2Clip(q, l.QGain, a.HeadDim, c.QKClip)
	inkling2Clip(k, nil, a.HeadDim, c.QKClip)
	inkling2Clip(r, l.RelativeGain, c.RelativeDim, c.RelativeClip)
	for start := 0; start < len(v); start += a.HeadDim {
		head := v[start:][:a.HeadDim]
		rmsNormUnitInto(head, head, c.Eps)
	}
	if a.Window == 0 && pos+1 > c.LogFloor {
		tau := 1 + c.LogAlpha*float32(math.Log(float64(pos+1)/float64(c.LogFloor)))
		for i := range q {
			q[i] *= tau
		}
		for i := range r {
			r[i] *= tau
		}
	}
	sink, err := inkling2Project(l.Sink, inputs[0])
	if err != nil {
		return nil, err
	}
	attn := inkling2Attention(s, c, a, q, k, v, r, l.RelativeBias, sink, pos)
	gate, err := inkling2Project(l.Gate, inputs[0])
	if err != nil {
		return nil, err
	}
	for i, g := range gate {
		attn[i] *= sigmoid32(g)
	}
	out, err := inkling2Project(l.Out, attn)
	if err != nil {
		return nil, err
	}
	return inkling2Conv(&s.conv[2], out, l.OutConv, nil, pos, c.ConvTaps, 0), nil
}

func inkling2LayerExperts(l *inkling2.Layer, st *inkling2Decode, c inkling2.Layout, a inkling2.LayerLayout, input []float32) ([]float32, error) {
	prob, err := inkling2Project(l.Router, input)
	if err != nil {
		return nil, err
	}
	for i, x := range prob {
		prob[i] = sigmoid32(x)
		st.routerOrder[i] = i
	}
	// Selection bias changes which experts run. Their mixing weights are
	// the original sigmoid probabilities, normalized across the selected set.
	slices.SortFunc(st.routerOrder, func(i, j int) int {
		x, y := prob[i], prob[j]
		if l.SelectBias != nil {
			x += l.SelectBias[i]
			y += l.SelectBias[j]
		}
		if x > y {
			return -1
		}
		if x < y {
			return 1
		}
		return i - j
	})
	selected := st.routerOrder[:a.TopK]
	mass := float32(1e-20)
	for _, id := range selected {
		mass += prob[id]
	}
	out := make([]float32, c.Dim)
	for _, id := range selected {
		fused, err := inkling2Project(l.GateUp[id], input)
		if err != nil {
			return nil, err
		}
		if l.GateUpScale != nil {
			for i := range fused {
				fused[i] *= l.GateUpScale[id]
			}
		}
		gate, up := fused[:a.Hidden], fused[a.Hidden:]
		for i, g := range gate {
			x := c.SituBeta * float32(math.Tanh(float64(g/c.SituBeta))) * sigmoid32(g)
			y := c.SituLinearBeta * float32(math.Tanh(float64(up[i]/c.SituLinearBeta)))
			gate[i] = x * y
		}
		proj, err := inkling2Project(l.Down[id], gate)
		if err != nil {
			return nil, err
		}
		weight := prob[id] / mass * c.ExpertScale
		if l.DownScale != nil {
			weight *= l.DownScale[id]
		}
		for i, v := range proj {
			out[i] += v * weight
		}
	}
	return out, nil
}

func (m *quantInkling2) visit(st *inkling2Decode, visit inkling2.Visit, cur []float32, blocks *[][]float32, messages [][]float32) ([]float32, error) {
	c := m.Layout
	l, a := &m.Layers[visit.Layer], c.Physical[visit.Layer]
	s := &st.states[visit.CacheSlot]
	var inputs [3][]float32
	if l.AttentionQuery != nil {
		mixed := inkling2Mix(*blocks, cur, l.AttentionQuery)
		if a.Window != 0 {
			inputs = [3][]float32{mixed[0], mixed[0], mixed[0]}
		} else {
			copy(inputs[:], mixed)
		}
	} else {
		inputs = [3][]float32{cur, cur, cur}
	}
	for i, input := range inputs {
		if a.Window != 0 && messages == nil && i != 0 {
			inputs[i] = inputs[0]
			continue
		}
		inputs[i] = make([]float32, c.Dim)
		if messages != nil {
			copy(inputs[i], input)
			if err := inkling2Apply(l.Controls[i], inputs[i], messages[i]); err != nil {
				return nil, err
			}
			input = inputs[i]
		}
		rmsNormInto(inputs[i], input, l.Norm[i], c.Eps)
	}
	attn, err := inkling2LayerAttention(l, s, c, a, inputs, st.position)
	if err != nil {
		return nil, err
	}
	if visit.Layer%c.ResidualBlock == 0 {
		norm := make([]float32, c.Dim)
		rmsNormUnitInto(norm, cur, 1e-6)
		*blocks = append(*blocks, norm)
	} else {
		for i, v := range cur {
			attn[i] += v
		}
	}
	ffnInput := inkling2Mix(*blocks, attn, l.FFNQuery)[0]
	if messages != nil {
		if err := inkling2Apply(l.Controls[3], ffnInput, messages[3]); err != nil {
			return nil, err
		}
	}
	rmsNormInto(ffnInput, ffnInput, l.FFNNorm, c.Eps)
	ffn, err := inkling2LayerExperts(l, st, c, a, ffnInput)
	if err != nil {
		return nil, err
	}
	ffn = inkling2Conv(&s.conv[3], ffn, l.FFNConv, nil, st.position, c.ConvTaps, 0)
	for i, v := range attn {
		ffn[i] += v
	}
	return ffn, nil
}

func (m *quantInkling2) newDecode() *inkling2Decode {
	return &inkling2Decode{states: make([]inkling2State, len(m.Layout.Visits)), logits: make([]float64, m.Layout.Vocab), routerOrder: make([]int, m.Layout.Experts)}
}

func (m *quantInkling2) decode(st *inkling2Decode, token int, output bool) ([]float64, error) {
	c := m.Layout
	if uint(token) >= uint(c.Vocab) || st.position >= c.Context {
		return nil, fmt.Errorf("nlp: Inkling 2 token %d or position %d exceeds model dimensions", token, st.position)
	}
	cur := make([]float32, c.Dim)
	if err := m.Embedding.GatherRowsF32(cur, []int{token}); err != nil {
		return nil, err
	}
	rmsNormInto(cur, cur, m.EmbeddingNorm, c.Eps)
	var blocks, bank [][]float32
	var prelude, bankOut []float32
	var preludeBlocks int
	for _, visit := range c.Visits {
		if visit.Layer == c.CoreStart {
			if visit.Pass == 0 {
				prelude, preludeBlocks = cur, len(blocks)
			} else {
				bank = slices.Clone(blocks[preludeBlocks+1:])
				bankOut, cur, blocks = cur, prelude, blocks[:preludeBlocks]
			}
		}
		var messages [][]float32
		if visit.Pass > 0 {
			messages = inkling2Mix(bank, bankOut, m.Layers[visit.Layer].MessageQuery)
		}
		var err error
		cur, err = m.visit(st, visit, cur, &blocks, messages)
		if err != nil {
			return nil, fmt.Errorf("nlp: Inkling 2 layer %d cache slot %d: %w", visit.Layer, visit.CacheSlot, err)
		}
	}
	st.position++
	if !output {
		return nil, nil
	}
	cur = inkling2Mix(blocks, cur, m.OutputQuery)[0]
	rmsNormInto(cur, cur, m.OutputNorm, c.Eps)
	logits, err := inkling2Project(m.Output, cur)
	if err != nil {
		return nil, err
	}
	for i, v := range logits {
		if c.Cap > 0 {
			v = c.Cap * float32(math.Tanh(float64(v/c.Cap)))
		}
		st.logits[i] = float64(v)
	}
	return st.logits, nil
}

func (m *quantInkling2) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 || len(prompt) > m.Layout.Context {
		return nil, fmt.Errorf("nlp: Inkling 2 prompt length must be in [1,%d]", m.Layout.Context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(m.Layout.Vocab) {
			return nil, fmt.Errorf("nlp: Inkling 2 prompt token %d is outside the vocabulary", token)
		}
	}
	out := slices.Clone(prompt)
	maxNew = min(maxNew, m.Layout.Context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	gc := generation.Resolve(opts)
	st := m.newDecode()
	for _, token := range prompt[:len(prompt)-1] {
		if _, err := m.decode(st, token, false); err != nil {
			return nil, err
		}
	}
	for range maxNew {
		logits, err := m.decode(st, out[len(out)-1], true)
		if err != nil {
			return nil, err
		}
		next := sampler.SampleWithHistory(logits, out)
		out = append(out, next)
		if gc.Stop(next, sampler) {
			break
		}
	}
	return out, nil
}

func (m *quantInkling2) Close() error { return nil }
