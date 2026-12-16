package vision

import (
	"errors"
	"fmt"
	"image"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Gemma3VisionProjector runs Gemma 3's SigLIP vision tower and projects a
// still image into the language model's embedding space, as llama.cpp's
// gemma3 projector does: a square image of image_size pixels becomes
// (image_size/patch)² patches, which are average-pooled by Merge on each side
// and projected to the text width.
type Gemma3VisionProjector struct {
	mu        sync.RWMutex
	raw       *gguf.RawFileHandle
	cfg       gemma3VisionGeometry
	patches   qwenVisionLinear
	position  *tensor.Tensor
	blocks    []gemma3VisionBlock
	postNorm  *nn.LayerNorm
	softNorm  []float32
	inputProj *tensor.Tensor // [width, output]: rows of the image width, as stored
	weights   []*nn.QuantLinear
}

type gemma3VisionGeometry struct {
	width, hidden, heads, output, patch, side, merge int
	eps                                              float64
	mean, std                                        [3]float32
}

type gemma3VisionBlock struct {
	attnNorm, ffnNorm      *nn.LayerNorm
	q, k, v, out, up, down qwenVisionLinear
}

// OpenGemma3VisionProjector loads a gemma3 vision GGUF (an mmproj file).
// Close releases the mapping.
func OpenGemma3VisionProjector(path string) (*Gemma3VisionProjector, error) {
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		return nil, err
	}
	m := &Gemma3VisionProjector{raw: raw}
	if err := m.load(); err != nil {
		_ = m.Close()
		return nil, err
	}
	return m, nil
}

// Close releases the projector's weights and checkpoint mapping.
func (m *Gemma3VisionProjector) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw == nil {
		return nil
	}
	var err error
	for _, w := range m.weights {
		err = errors.Join(err, w.Close())
	}
	err = errors.Join(err, m.raw.Close())
	m.raw = nil
	return err
}

// Tokens reports how many embeddings Project returns for every image.
func (m *Gemma3VisionProjector) Tokens() int {
	n := m.cfg.side / m.cfg.patch / m.cfg.merge
	return n * n
}

func (m *Gemma3VisionProjector) load() error {
	meta := m.raw.Metadata
	if meta["general.architecture"] != "clip" || meta["clip.has_vision_encoder"] != true ||
		meta["clip.projector_type"] != "gemma3" {
		return fmt.Errorf("vision: expected a gemma3 vision GGUF")
	}
	var err error
	number := func(key string, fallback int) int {
		if err != nil {
			return 0
		}
		value, found := meta["clip.vision."+key]
		if !found && fallback > 0 {
			return fallback
		}
		n, ok := value.(uint32)
		if !ok || n == 0 || uint64(n) > math.MaxInt32 {
			err = fmt.Errorf("vision: invalid clip.vision.%s", key)
			return 0
		}
		return int(n)
	}
	c := &m.cfg
	c.width = number("embedding_length", 0)
	c.hidden = number("feed_forward_length", 0)
	c.heads = number("attention.head_count", 0)
	c.output = number("projection_dim", 0)
	c.patch = number("patch_size", 0)
	c.side = number("image_size", 0)
	// Every Gemma 3 size pools 4×4 patches; llama.cpp reads an override.
	c.merge = number("projector.scale_factor", 4)
	layers := number("block_count", 0)
	if err != nil {
		return err
	}
	grid := c.side / c.patch
	if c.side%c.patch != 0 || grid%c.merge != 0 || c.width%c.heads != 0 || layers > len(m.raw.Tensors)/16 ||
		c.patch > 1024 || c.side > 1<<14 || c.width > math.MaxInt32/4/c.patch/c.patch {
		return fmt.Errorf("vision: invalid Gemma 3 vision geometry")
	}
	eps, ok := meta["clip.vision.attention.layer_norm_epsilon"].(float32)
	if !ok || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return fmt.Errorf("vision: invalid Gemma 3 layer normalization epsilon")
	}
	c.eps = float64(eps)
	for i, key := range []string{"clip.vision.image_mean", "clip.vision.image_std"} {
		value, ok := meta[key].([]any)
		if !ok || len(value) != 3 {
			return fmt.Errorf("vision: %s must have three channels", key)
		}
		for ch, v := range value {
			f, ok := v.(float32)
			if !ok || math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) || i == 1 && f <= 0 {
				return fmt.Errorf("vision: invalid value in %s", key)
			}
			if i == 0 {
				c.mean[ch] = f
			} else {
				c.std[ch] = f
			}
		}
	}
	w := visionTensors{raw: m.raw}
	m.patches = w.linear("v.patch_embd.weight", "v.patch_embd.bias", tensor.Shape{c.width, 3, c.patch, c.patch})
	m.position = w.dense("v.position_embd.weight", tensor.Shape{grid * grid, c.width})
	m.blocks = make([]gemma3VisionBlock, layers)
	square := func(prefix string) qwenVisionLinear {
		return w.linear(prefix+".weight", prefix+".bias", tensor.Shape{c.width, c.width})
	}
	for i := range m.blocks {
		p := fmt.Sprintf("v.blk.%d.", i)
		// Some converters store SigLIP's fc1 as ffn_down and fc2 as ffn_up;
		// as llama.cpp does, tell them apart by shape.
		up, down := p+"ffn_up", p+"ffn_down"
		if t, ok := m.raw.Tensors[down+".weight"]; ok && t.Shape.Equal(tensor.Shape{c.hidden, c.width}) {
			up, down = down, up
		}
		m.blocks[i] = gemma3VisionBlock{
			attnNorm: w.norm(p+"ln1", c.width, c.eps), ffnNorm: w.norm(p+"ln2", c.width, c.eps),
			q: square(p + "attn_q"), k: square(p + "attn_k"), v: square(p + "attn_v"), out: square(p + "attn_out"),
			up:   w.linear(up+".weight", up+".bias", tensor.Shape{c.hidden, c.width}),
			down: w.linear(down+".weight", down+".bias", tensor.Shape{c.width, c.hidden}),
		}
	}
	m.postNorm = w.norm("v.post_ln", c.width, c.eps)
	if soft := w.dense("mm.soft_emb_norm.weight", tensor.Shape{c.width}); soft != nil {
		m.softNorm = soft.Storage().F32()
	}
	m.inputProj = w.dense("mm.input_projection.weight", tensor.Shape{c.width, c.output})
	m.weights = w.weights
	return w.err
}

// Project encodes one RGB still image into Tokens() rows of the language
// model's width, ordered left to right, then top to bottom.
func (m *Gemma3VisionProjector) Project(ctx *backend.Context, img image.Image) (*tensor.Tensor, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == nil || img == nil {
		return nil, fmt.Errorf("vision: projection needs a live Gemma 3 projector and an image")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Recorder != nil {
		return nil, fmt.Errorf("vision: Gemma 3 projection requires an eager context")
	}
	c := m.cfg
	rgb, err := gemma3Square(img, c.side)
	if err != nil {
		return nil, err
	}
	x, err := m.patches.forward(ctx, squarePatches(rgb, c.side, c.patch, c.mean, c.std))
	if err != nil {
		return nil, err
	}
	if x, err = qwenVisionOp(ctx, backend.OpAdd, nil, x, m.position); err != nil {
		return nil, err
	}
	for i, b := range m.blocks {
		if x, err = b.forward(ctx, x, c.heads); err != nil {
			return nil, fmt.Errorf("vision: Gemma 3 encoder block %d: %w", i, err)
		}
	}
	if x, err = m.postNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	pooled := averagePatches(x.Contiguous().Storage().F32(), c.side/c.patch, c.merge, c.width)
	rmsScale(pooled, m.softNorm, c.eps)
	tokens := len(pooled) / c.width
	return qwenVisionOp(ctx, backend.OpMatMul, nil, tensor.WrapFloat32(tensor.Shape{tokens, c.width}, pooled), m.inputProj)
}

func (b gemma3VisionBlock) forward(ctx *backend.Context, x *tensor.Tensor, heads int) (*tensor.Tensor, error) {
	h, err := b.attnNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	var qkv [3]*tensor.Tensor
	for i, l := range []qwenVisionLinear{b.q, b.k, b.v} {
		if qkv[i], err = l.forward(ctx, h); err != nil {
			return nil, err
		}
	}
	attn, err := qwenVisionOp(ctx, backend.OpMHA, backend.AttnAttrs{Heads: heads}, qkv[:]...)
	if err != nil {
		return nil, err
	}
	if attn, err = b.out.forward(ctx, attn); err != nil {
		return nil, err
	}
	if x, err = qwenVisionOp(ctx, backend.OpAdd, nil, x, attn); err != nil {
		return nil, err
	}
	if h, err = b.ffnNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	if h, err = b.up.forward(ctx, h); err != nil {
		return nil, err
	}
	h = h.Contiguous()
	qwenVisionGELU(h.Storage().F32())
	if h, err = b.down.forward(ctx, h); err != nil {
		return nil, err
	}
	return qwenVisionOp(ctx, backend.OpAdd, nil, x, h)
}

// gemma3Square scales the image into a side×side square with antialiased
// bilinear filtering, keeping its aspect ratio, and centers it on black, as
// llama.cpp's fixed-size preprocessing does.
func gemma3Square(img image.Image, side int) ([]uint8, error) {
	src := img.Bounds().Size()
	if !validRGBSize(src) {
		return nil, fmt.Errorf("vision: invalid image size %v", src)
	}
	scale := min(float32(side)/float32(src.X), float32(side)/float32(src.Y))
	size := image.Pt(
		min(int(math.Ceil(float64(float32(src.X)*scale))), side),
		min(int(math.Ceil(float64(float32(src.Y)*scale))), side))
	scaled, err := resizeRGB(img, size, bilinearFilter)
	if err != nil {
		return nil, err
	}
	if size.X == side && size.Y == side {
		return scaled, nil
	}
	out := make([]uint8, 3*side*side)
	x0, y0 := (side-size.X)/2, (side-size.Y)/2
	for y := range size.Y {
		copy(out[3*((y0+y)*side+x0):], scaled[3*y*size.X:][:3*size.X])
	}
	return out, nil
}

// squarePatches returns normalized patch rows in raster order, each laid out
// channel, row, column like a convolution kernel.
func squarePatches(rgb []uint8, side, patch int, mean, std [3]float32) *tensor.Tensor {
	grid, area := side/patch, patch*patch
	out := tensor.New(tensor.F32, tensor.Shape{grid * grid, 3 * area})
	data := out.Storage().F32()
	for py := range grid {
		for px := range grid {
			dst := data[(py*grid+px)*3*area:][:3*area]
			for y := range patch {
				row := rgb[3*((py*patch+y)*side+px*patch):][:3*patch]
				for x := range patch {
					for ch, value := range row[3*x : 3*x+3] {
						dst[ch*area+y*patch+x] = normalizeImageValue(float32(value)*(1.0/255), mean[ch], std[ch])
					}
				}
			}
		}
	}
	return out
}

// averagePatches averages each merge×merge block of a grid×grid raster of
// width-wide rows.
func averagePatches(x []float32, grid, merge, width int) []float32 {
	cells := grid / merge
	out := make([]float32, cells*cells*width)
	scale := 1 / float32(merge*merge)
	for cy := range cells {
		for cx := range cells {
			dst := out[(cy*cells+cx)*width:][:width]
			for dy := range merge {
				for dx := range merge {
					src := x[((cy*merge+dy)*grid+cx*merge+dx)*width:][:width]
					for i, v := range src {
						dst[i] += v
					}
				}
			}
			for i := range dst {
				dst[i] *= scale
			}
		}
	}
	return out
}

// rmsScale normalizes each gain-wide row to unit root mean square and
// multiplies it by gain.
func rmsScale(x, gain []float32, eps float64) {
	width := len(gain)
	for start := 0; start < len(x); start += width {
		row := x[start : start+width]
		var sum float64
		for _, v := range row {
			sum += float64(v) * float64(v)
		}
		scale := float32(1 / math.Sqrt(sum/float64(width)+eps))
		for i := range row {
			row[i] *= scale * gain[i]
		}
	}
}

// visionTensors reads mmproj tensors, keeping matrices in their encoded
// format and recording the first error.
type visionTensors struct {
	raw     *gguf.RawFileHandle
	weights []*nn.QuantLinear
	err     error
}

func (w *visionTensors) dense(name string, shape tensor.Shape) *tensor.Tensor {
	if w.err != nil {
		return nil
	}
	q, ok := w.raw.Tensors[name]
	if !ok || !q.Shape.Equal(shape) {
		w.err = fmt.Errorf("vision: %s has shape %v, want %v", name, q.Shape, shape)
		return nil
	}
	var t *tensor.Tensor
	t, w.err = q.Dequantize()
	return t
}

// linear loads an [out, ...] matrix as out rows of the remaining axes.
func (w *visionTensors) linear(name, biasName string, shape tensor.Shape) qwenVisionLinear {
	if w.err != nil {
		return qwenVisionLinear{}
	}
	q, ok := w.raw.Tensors[name]
	if !ok || !q.Shape.Equal(shape) {
		w.err = fmt.Errorf("vision: %s has shape %v, want %v", name, q.Shape, shape)
		return qwenVisionLinear{}
	}
	in, out := 1, shape[0]
	for _, n := range shape[1:] {
		in *= n
	}
	q.Shape = tensor.Shape{out, in}
	var weight *nn.QuantLinear
	if pages, off, mapped := w.raw.MappedTensorPages(name); mapped {
		weight, w.err = nn.NewMappedQuantLinear(q, pages, off)
	} else if w.err = q.GatherRowsF32(nil, nil); w.err == nil {
		weight = &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}
	}
	if w.err != nil {
		return qwenVisionLinear{}
	}
	w.weights = append(w.weights, weight)
	return qwenVisionLinear{name, weight, w.dense(biasName, tensor.Shape{out})}
}

func (w *visionTensors) norm(prefix string, width int, eps float64) *nn.LayerNorm {
	return &nn.LayerNorm{Gamma: w.dense(prefix+".weight", tensor.Shape{width}),
		Beta: w.dense(prefix+".bias", tensor.Shape{width}), Eps: eps}
}
