package audio

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mmproj"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Qwen3Projector converts 16 kHz audio to Qwen3-ASR language model embeddings.
type Qwen3Projector struct {
	mu                             sync.RWMutex
	raw                            *gguf.RawFileHandle
	weights                        []*nn.QuantLinear
	width, hidden, heads, channels int
	conv                           [3]mmproj.Linear
	stem, up, down                 mmproj.Linear
	position                       *tensor.Tensor
	encoder                        mmproj.Encoder
	norm                           *nn.LayerNorm
}

// OpenQwen3Projector opens the audio tower and projection layers of a
// qwen3a mmproj GGUF. Close releases its mapped weights.
func OpenQwen3Projector(path string) (*Qwen3Projector, error) {
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		return nil, err
	}
	p := &Qwen3Projector{raw: raw}
	if err = p.load(); err != nil {
		p.Close()
		return nil, err
	}
	return p, nil
}

// Close waits for in-flight projections and releases the model.
func (p *Qwen3Projector) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.raw == nil {
		return nil
	}
	err := p.encoder.Close()
	for _, w := range p.weights {
		err = errors.Join(err, w.Close())
	}
	err = errors.Join(err, p.raw.Close())
	p.raw = nil
	return err
}

func (p *Qwen3Projector) load() error {
	meta := p.raw.Metadata
	if meta["general.architecture"] != "clip" || meta["clip.has_audio_encoder"] != true || meta["clip.audio.projector_type"] != "qwen3a" {
		return errors.New("audio: expected a qwen3a audio projector")
	}
	number := func(key string) int { n, _ := meta["clip.audio."+key].(uint32); return int(n) }
	p.width, p.hidden, p.heads = number("embedding_length"), number("feed_forward_length"), number("attention.head_count")
	layers, output := number("block_count"), number("projection_dim")
	eps, _ := meta["clip.audio.attention.layer_norm_epsilon"].(float32)
	conv := p.raw.Tensors["a.conv2d.1.weight"].Shape
	pos := p.raw.Tensors["a.position_embd.weight"].Shape
	if number("num_mel_bins") != 128 || p.width < 1 || p.width > 16384 || p.hidden < 1 || p.hidden > 65536 ||
		p.heads < 1 || p.width%p.heads != 0 || layers < 1 || layers > len(p.raw.Tensors)/16 ||
		output < 1 || output > 65536 || !(eps > 0 && eps <= 1) || len(conv) != 4 || conv[0] < 1 || conv[0] > 2048 ||
		len(pos) != 2 || pos[0] < 13 || pos[0] > 65536 {
		return errors.New("audio: invalid Qwen3-ASR geometry")
	}
	p.channels = conv[0]
	w := mmproj.Tensors{Raw: p.raw}
	in := 1
	for i := range p.conv {
		name := fmt.Sprintf("a.conv2d.%d", i+1)
		p.conv[i] = w.Linear(name+".weight", "", tensor.Shape{p.channels, in, 3, 3})
		if bias := w.Dense(name+".bias", tensor.Shape{p.channels, 1, 1}); bias != nil {
			p.conv[i].Bias, w.Err = bias.Reshape(tensor.Shape{p.channels})
		}
		in = p.channels
	}
	p.stem = w.Linear("a.conv_out.weight", "", tensor.Shape{p.width, 16 * p.channels})
	p.position = w.Dense("a.position_embd.weight", tensor.Shape{pos[0], p.width})
	linear := func(name string, in, out int) mmproj.Linear {
		return w.Linear(name+".weight", name+".bias", tensor.Shape{out, in})
	}
	p.encoder.Blocks = make([]mmproj.Block, layers)
	for i := range p.encoder.Blocks {
		name := fmt.Sprintf("a.blk.%d.", i)
		square := func(key string) mmproj.Linear { return linear(name+key, p.width, p.width) }
		p.encoder.Blocks[i] = mmproj.Block{
			AttnNorm: w.Norm(name+"ln1", p.width, float64(eps)), FFNNorm: w.Norm(name+"ln2", p.width, float64(eps)),
			Q: square("attn_q"), K: square("attn_k"), V: square("attn_v"), Out: square("attn_out"),
			Up: linear(name+"ffn_up", p.width, p.hidden), Down: linear(name+"ffn_down", p.hidden, p.width), ExactGELU: true,
		}
	}
	p.norm = w.Norm("a.post_ln", p.width, float64(eps))
	p.up = linear("mm.a.mlp.1", p.width, p.width)
	p.down = linear("mm.a.mlp.2", p.width, output)
	p.weights = w.Weights
	return w.Err
}

// OutputWidth reports the required language-model embedding width.
func (p *Qwen3Projector) OutputWidth() int { return p.down.Weight.Out }

// Qwen3Tokens reports how many rows a Qwen3-ASR projector emits for
// the given number of 16 kHz samples. Sub-hop recordings have no rows.
func Qwen3Tokens(samples int) int {
	return qwenAudioRows(max(0, samples) / hop)
}

// Project encodes normalized mono 16 kHz samples into float32 rows in
// chronological order. Each 800-frame window attends independently.
func (p *Qwen3Projector) Project(ctx *backend.Context, samples []float32) (*tensor.Tensor, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.raw == nil {
		return nil, errors.New("audio: closed Qwen3 projector")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Recorder != nil {
		return nil, errors.New("audio: projection requires an eager context")
	}
	mel, err := WhisperLogMel(samples, 128)
	if err != nil {
		return nil, err
	}
	frames := mel.Shape()[1]
	rows := qwenAudioRows(frames)
	if rows > math.MaxInt/4/p.OutputWidth() {
		return nil, errors.New("audio: projection too large")
	}
	out := make([]float32, 0, rows*p.OutputWidth())
	for start := 0; start < frames; start += 800 {
		length := min(frames-start, 800)
		y, err := p.window(ctx, mel.Storage().F32(), frames, start, length)
		if err != nil {
			return nil, err
		}
		y = y.Contiguous()
		out = append(out, y.Storage().F32()[y.Offset():][:qwenAudioRows(length)*p.OutputWidth()]...)
	}
	return tensor.WrapFloat32(tensor.Shape{rows, p.OutputWidth()}, out), nil
}

func qwenAudioRows(frames int) int { return frames/100*13 + (frames%100+7)/8 }

func (p *Qwen3Projector) window(ctx *backend.Context, mel []float32, frames, start, length int) (*tensor.Tensor, error) {
	chunks := (length + 99) / 100
	// Rows are [chunk,frequency,time,channel]. Zero pad the last chunk.
	x := make([]float32, chunks*128*100)
	for c := range chunks {
		n := min(100, length-c*100)
		for h := range 128 {
			copy(x[(c*128+h)*100:][:n], mel[h*frames+start+c*100:][:n])
		}
	}
	channels, height, width := 1, 128, 100
	for _, conv := range p.conv {
		cols := convColumns(x, chunks, height, width, channels)
		y, err := conv.Forward(ctx, cols)
		if err != nil {
			return nil, err
		}
		y = y.Contiguous()
		height, width, channels = (height+1)/2, (width+1)/2, p.channels
		x = y.Storage().F32()[y.Offset():][:chunks*height*width*channels]
		mmproj.GELU(x, true)
	}
	rows := qwenAudioRows(length)
	flat := make([]float32, rows*height*channels)
	for row := range rows {
		for h := range height {
			src := x[((row/width*height+h)*width+row%width)*channels:][:channels]
			for c, v := range src {
				flat[(row*channels+c)*height+h] = v
			}
		}
	}
	y, err := p.stem.Forward(ctx, tensor.WrapFloat32(tensor.Shape{rows, height * channels}, flat))
	if err != nil {
		return nil, err
	}
	y = y.Contiguous()
	data, pos := y.Storage().F32()[y.Offset():], p.position.Storage().F32()
	for r := range rows {
		for j := range p.width {
			data[r*p.width+j] += pos[(r%13)*p.width+j]
		}
	}
	y, err = p.encoder.Forward(ctx, p.raw, y, nil, p.heads, p.hidden)
	if err != nil {
		return nil, err
	}
	y, err = p.norm.Forward(ctx, y)
	if err != nil {
		return nil, err
	}
	y, err = p.up.Forward(ctx, y)
	if err != nil {
		return nil, err
	}
	y = y.Contiguous()
	mmproj.GELU(y.Storage().F32()[y.Offset():][:rows*p.width], true)
	return p.down.Forward(ctx, y)
}

// convColumns lowers 3×3 stride-two, padding-one cross-correlation to
// the same mapped matrix projection used by the transformer.
func convColumns(x []float32, batch, h, w, channels int) *tensor.Tensor {
	oh, ow := (h+1)/2, (w+1)/2
	cols := make([]float32, batch*oh*ow*channels*9)
	parallel.Rows(batch*oh, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			b, y := row/oh, 2*(row%oh)-1
			for col := range ow {
				dst := cols[(row*ow+col)*channels*9:][:channels*9]
				for ky := range 3 {
					if y+ky < 0 || y+ky >= h {
						continue
					}
					for kx := range 3 {
						j := 2*col + kx - 1
						if j < 0 || j >= w {
							continue
						}
						src := x[((b*h+y+ky)*w+j)*channels:][:channels]
						for c, v := range src {
							dst[c*9+ky*3+kx] = v
						}
					}
				}
			}
		}
	})
	return tensor.WrapFloat32(tensor.Shape{batch * oh * ow, channels * 9}, cols)
}
