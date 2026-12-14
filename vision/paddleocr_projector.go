package vision

import (
	"errors"
	"fmt"
	"image"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// paddleOCRProjectorNormEps is the projector's input LayerNorm epsilon. The
// original model hard-codes it; the GGUF does not store it.
const paddleOCRProjectorNormEps = 1e-5

type paddleOCRBlock struct {
	attnNorm, ffnNorm      *nn.LayerNorm
	q, k, v, out, up, down qwenVisionLinear
}

// PaddleOCRProjector runs the PaddleOCR-VL vision tower and projector: a
// SigLIP-style encoder at native resolution with 2-D rotary attention, then a
// 2×2 patch merge and a two-layer GELU MLP into the language model's embedding
// space. It keeps GGUF matrices in their checkpoint encoding until use.
//
// The learned position table is resized to the patch grid with bilinear
// interpolation (align_corners=False, no antialiasing), as in PaddlePaddle's
// original implementation. transformers and llama.cpp each resize it
// differently when the grid is not the table's own size.
type PaddleOCRProjector struct {
	mu                  sync.RWMutex
	raw                 *gguf.RawFileHandle
	cfg                 qwenVisionGeometry
	side                int // the position table is side × side
	patch               qwenVisionLinear
	position            *tensor.Tensor
	postNorm, inputNorm *nn.LayerNorm
	blocks              []paddleOCRBlock
	mergeUp, mergeOut   qwenVisionLinear
	weights             []*nn.QuantLinear
}

// OpenPaddleOCRProjector loads a PaddleOCR-VL mmproj GGUF (clip projector
// type "paddleocr"). Close releases the mapping and resident weights.
func OpenPaddleOCRProjector(path string) (*PaddleOCRProjector, error) {
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		return nil, err
	}
	model := &PaddleOCRProjector{raw: raw}
	if err := model.load(); err != nil {
		_ = model.Close()
		return nil, err
	}
	return model, nil
}

// Close releases the projector's resident weights and checkpoint mapping.
func (m *PaddleOCRProjector) Close() error {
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

func (m *PaddleOCRProjector) load() error {
	meta := m.raw.Metadata
	if meta["general.architecture"] != "clip" || meta["clip.has_vision_encoder"] != true ||
		meta["clip.projector_type"] != "paddleocr" {
		return fmt.Errorf("vision: expected a paddleocr vision GGUF")
	}
	var err error
	number := func(key string) int {
		if err != nil {
			return 0
		}
		n, ok := meta["clip.vision."+key].(uint32)
		if !ok || n == 0 || uint64(n) > math.MaxInt32 {
			err = fmt.Errorf("vision: invalid clip.vision.%s", key)
			return 0
		}
		return int(n)
	}
	cfg := &m.cfg
	cfg.width = number("embedding_length")
	cfg.hidden = number("feed_forward_length")
	cfg.heads = number("attention.head_count")
	cfg.output = number("projection_dim")
	cfg.patch = number("patch_size")
	layers := number("block_count")
	cfg.minPixels = number("image_min_pixels")
	cfg.maxPixels = number("image_max_pixels")
	if err != nil {
		return err
	}
	unit := 2 * cfg.patch
	if cfg.width%cfg.heads != 0 || cfg.width/cfg.heads%4 != 0 || cfg.patch > math.MaxInt32/12/cfg.patch ||
		cfg.width > math.MaxInt32/4 || layers > len(m.raw.Tensors)/16 || unit > math.MaxInt32/unit ||
		cfg.maxPixels < cfg.minPixels || cfg.minPixels < unit*unit {
		return fmt.Errorf("vision: invalid PaddleOCR vision geometry")
	}
	eps, ok := meta["clip.vision.attention.layer_norm_epsilon"].(float32)
	if !ok || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return fmt.Errorf("vision: invalid PaddleOCR layer normalization epsilon")
	}
	cfg.eps = float64(eps)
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
				cfg.mean[ch] = f
			} else {
				cfg.std[ch] = f
			}
		}
	}
	positions, ok := m.raw.Tensors["v.position_embd.weight"]
	if !ok || len(positions.Shape) != 2 || positions.Shape[1] != cfg.width {
		return fmt.Errorf("vision: PaddleOCR GGUF needs a [positions, %d] v.position_embd.weight", cfg.width)
	}
	m.side = int(math.Sqrt(float64(positions.Shape[0])))
	if m.side < 1 || m.side*m.side != positions.Shape[0] {
		return fmt.Errorf("vision: PaddleOCR position table of %d rows is not square", positions.Shape[0])
	}

	dense := func(name string, shape tensor.Shape) *tensor.Tensor {
		if err != nil {
			return nil
		}
		q, ok := m.raw.Tensors[name]
		if !ok || !q.Shape.Equal(shape) {
			err = fmt.Errorf("vision: %s has shape %v, want %v", name, q.Shape, shape)
			return nil
		}
		var t *tensor.Tensor
		if t, err = q.Dequantize(); err == nil && t.Dtype() != tensor.F32 {
			t = t.Cast(tensor.F32).Contiguous()
		}
		return t
	}
	loadLinear := func(name, biasName string, shape tensor.Shape) qwenVisionLinear {
		if err != nil {
			return qwenVisionLinear{}
		}
		q, ok := m.raw.Tensors[name]
		if !ok || !q.Shape.Equal(shape) {
			err = fmt.Errorf("vision: %s has shape %v, want %v", name, q.Shape, shape)
			return qwenVisionLinear{}
		}
		in, out := 1, shape[0]
		for _, width := range shape[1:] {
			in *= width
		}
		q.Shape = tensor.Shape{out, in}
		var weight *nn.QuantLinear
		if pages, off, mapped := m.raw.MappedTensorPages(name); mapped {
			weight, err = nn.NewMappedQuantLinear(q, pages, off)
		} else if err = q.GatherRowsF32(nil, nil); err == nil {
			weight = &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}
		}
		if err != nil {
			return qwenVisionLinear{}
		}
		m.weights = append(m.weights, weight)
		return qwenVisionLinear{weight, dense(biasName, tensor.Shape{out})}
	}
	linear := func(prefix string, in, out int) qwenVisionLinear {
		return loadLinear(prefix+".weight", prefix+".bias", tensor.Shape{out, in})
	}
	norm := func(prefix string, width int, eps float64) *nn.LayerNorm {
		return &nn.LayerNorm{Gamma: dense(prefix+".weight", tensor.Shape{width}),
			Beta: dense(prefix+".bias", tensor.Shape{width}), Eps: eps}
	}
	m.patch = loadLinear("v.patch_embd.weight", "v.patch_embd.bias", tensor.Shape{cfg.width, 3, cfg.patch, cfg.patch})
	m.position = dense("v.position_embd.weight", tensor.Shape{m.side * m.side, cfg.width})
	m.postNorm = norm("v.post_ln", cfg.width, cfg.eps)
	m.inputNorm = norm("mm.input_norm", cfg.width, paddleOCRProjectorNormEps)
	m.blocks = make([]paddleOCRBlock, layers)
	for i := range m.blocks {
		p := fmt.Sprintf("v.blk.%d.", i)
		m.blocks[i] = paddleOCRBlock{attnNorm: norm(p+"ln1", cfg.width, cfg.eps), ffnNorm: norm(p+"ln2", cfg.width, cfg.eps),
			q: linear(p+"attn_q", cfg.width, cfg.width), k: linear(p+"attn_k", cfg.width, cfg.width),
			v: linear(p+"attn_v", cfg.width, cfg.width), out: linear(p+"attn_out", cfg.width, cfg.width),
			up: linear(p+"ffn_up", cfg.width, cfg.hidden), down: linear(p+"ffn_down", cfg.hidden, cfg.width)}
	}
	m.mergeUp = linear("mm.1", 4*cfg.width, 4*cfg.width)
	m.mergeOut = linear("mm.2", 4*cfg.width, cfg.output)
	return err
}

// OutputWidth is the width of each projected row, the language model's
// embedding width.
func (m *PaddleOCRProjector) OutputWidth() int { return m.cfg.output }

// Project encodes one RGB image. The image is resized so that both sides are
// multiples of twice the patch size and its area fits the checkpoint's pixel
// budget. Rows of the F32 result are 2×2-patch tiles, left to right, then top
// to bottom; the returned point is the tile grid.
func (m *PaddleOCRProjector) Project(ctx *backend.Context, img image.Image) (*tensor.Tensor, image.Point, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == nil || img == nil {
		return nil, image.Point{}, fmt.Errorf("vision: projection needs a live PaddleOCR projector and an image")
	}
	size, err := paddleOCRImageSize(img.Bounds().Size(), 2*m.cfg.patch, m.cfg.minPixels, m.cfg.maxPixels)
	if err != nil {
		return nil, image.Point{}, err
	}
	rgb, err := resizeQwenRGB(img, size)
	if err != nil {
		return nil, image.Point{}, err
	}
	return m.projectRGB(ctx, rgb, size)
}

func (m *PaddleOCRProjector) projectRGB(ctx *backend.Context, rgb []uint8, size image.Point) (*tensor.Tensor, image.Point, error) {
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Recorder != nil {
		return nil, image.Point{}, fmt.Errorf("vision: PaddleOCR projection requires an eager context")
	}
	c := m.cfg
	unit := 2 * c.patch
	if size.X <= 0 || size.Y <= 0 || size.X%unit != 0 || size.Y%unit != 0 || len(rgb) != 3*size.X*size.Y {
		return nil, image.Point{}, fmt.Errorf("vision: PaddleOCR image %v is not a whole number of %d-pixel tiles", size, unit)
	}
	input, coords := qwenPatches(rgb, size, c.patch, c.mean, c.std)
	grid := image.Pt(size.X/c.patch, size.Y/c.patch)
	y, err := m.forward(ctx, input, coords, grid)
	if err != nil {
		return nil, image.Point{}, err
	}
	return y, image.Pt(grid.X/2, grid.Y/2), nil
}

func (m *PaddleOCRProjector) forward(ctx *backend.Context, patches *tensor.Tensor, coords []image.Point, grid image.Point) (*tensor.Tensor, error) {
	x, err := m.patch.forward(ctx, patches)
	if err != nil {
		return nil, err
	}
	x = x.Contiguous()
	if err := addPaddleOCRPosition(x.Storage().F32(), m.position.Storage().F32(), coords, grid, m.side, m.cfg.width); err != nil {
		return nil, err
	}
	rotary := qwenVisionRotary(coords, m.cfg.width/m.cfg.heads)
	for i, layer := range m.blocks {
		if x, err = layer.forward(ctx, x, rotary, m.cfg.heads); err != nil {
			return nil, fmt.Errorf("vision: PaddleOCR encoder block %d: %w", i, err)
		}
	}
	if x, err = m.postNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	if x, err = m.inputNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	tiles, err := x.Contiguous().Reshape(tensor.Shape{len(coords) / 4, 4 * m.cfg.width})
	if err != nil {
		return nil, err
	}
	features, err := m.mergeUp.forward(ctx, tiles)
	if err != nil {
		return nil, err
	}
	if features, err = qwenVisionOp(ctx, backend.OpGELU, nil, features); err != nil {
		return nil, err
	}
	return m.mergeOut.forward(ctx, features)
}

func (l paddleOCRBlock) forward(ctx *backend.Context, x *tensor.Tensor, rotary []float32, heads int) (*tensor.Tensor, error) {
	h, err := l.attnNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	var qkv [3]*tensor.Tensor
	for i, proj := range [3]qwenVisionLinear{l.q, l.k, l.v} {
		if qkv[i], err = proj.forward(ctx, h); err != nil {
			return nil, err
		}
		qkv[i] = qkv[i].Contiguous()
	}
	width := x.Shape()[1]
	rotateQwenVision(qkv[0].Storage().F32(), qkv[1].Storage().F32(), rotary, heads, width/heads)
	attn, err := qwenVisionOp(ctx, backend.OpMHA, backend.AttnAttrs{Heads: heads}, qkv[:]...)
	if err != nil {
		return nil, err
	}
	if attn, err = l.out.forward(ctx, attn); err != nil {
		return nil, err
	}
	if x, err = qwenVisionOp(ctx, backend.OpAdd, nil, x, attn); err != nil {
		return nil, err
	}
	if h, err = l.ffnNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	if h, err = l.up.forward(ctx, h); err != nil {
		return nil, err
	}
	h = h.Contiguous()
	qwenVisionGELU(h.Storage().F32())
	if h, err = l.down.forward(ctx, h); err != nil {
		return nil, err
	}
	return qwenVisionOp(ctx, backend.OpAdd, nil, x, h)
}

// addPaddleOCRPosition adds the side × side position table, bilinearly
// resized to the patch grid with half-pixel centres (align_corners=False).
func addPaddleOCRPosition(dst, table []float32, coords []image.Point, grid image.Point, side, width int) error {
	ty, err := spatialpad.UpsampleTaps(side, grid.Y, backend.UpsampleBilinear)
	if err != nil {
		return err
	}
	tx, err := spatialpad.UpsampleTaps(side, grid.X, backend.UpsampleBilinear)
	if err != nil {
		return err
	}
	for i, p := range coords {
		row := dst[i*width:][:width]
		for _, a := range ty[p.Y] {
			for _, b := range tx[p.X] {
				w := float32(a.Weight * b.Weight)
				if w == 0 {
					continue
				}
				src := table[(a.Index*side+b.Index)*width:][:width]
				for j, v := range src {
					row[j] += w * v
				}
			}
		}
	}
	return nil
}

// paddleOCRImageSize is the original image processor's smart_resize: a side
// shorter than one tile is scaled up to a tile first, then both sides are
// rounded to tiles (half to even) and the area is fitted to the pixel budget.
func paddleOCRImageSize(src image.Point, unit, minPixels, maxPixels int) (image.Point, error) {
	if src.X <= 0 || src.Y <= 0 || src.X > math.MaxInt/3/src.Y {
		return image.Point{}, fmt.Errorf("vision: invalid PaddleOCR image dimensions %v", src)
	}
	w, h, tile := float64(src.X), float64(src.Y), float64(unit)
	if h < tile {
		w, h = math.RoundToEven(w*tile/h), tile
	}
	if w < tile {
		h, w = math.RoundToEven(h*tile/w), tile
	}
	if max(w, h)/min(w, h) > 200 {
		return image.Point{}, fmt.Errorf("vision: PaddleOCR image %v is more than 200 times wider than tall or the reverse", src)
	}
	rw, rh := math.RoundToEven(w/tile)*tile, math.RoundToEven(h/tile)*tile
	switch pixels := rw * rh; {
	case pixels > float64(maxPixels):
		beta := math.Sqrt(w * h / float64(maxPixels))
		rw, rh = math.Floor(w/beta/tile)*tile, math.Floor(h/beta/tile)*tile
	case pixels < float64(minPixels):
		beta := math.Sqrt(float64(minPixels) / (w * h))
		rw, rh = math.Ceil(w*beta/tile)*tile, math.Ceil(h*beta/tile)*tile
	}
	if rw < tile || rh < tile {
		return image.Point{}, fmt.Errorf("vision: PaddleOCR image %v resizes to less than one tile", src)
	}
	return image.Pt(int(rw), int(rh)), nil
}
