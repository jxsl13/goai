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

type qwenVisionGeometry struct {
	width, hidden, heads, output, patch, grid int
	minPixels, maxPixels                      int
	eps                                       float64
	mean, std                                 [3]float32
}

type qwenVisionLinear struct {
	name   string
	weight *nn.QuantLinear
	bias   *tensor.Tensor
}

type qwenVisionBlock struct {
	attnNorm, ffnNorm  *nn.LayerNorm
	qkv, out, up, down qwenVisionLinear
}

// QwenVisionProjector runs a Qwen3.5-style vision tower and projects its
// spatial tiles into the language model's embedding space. It keeps GGUF
// matrices in their encoded checkpoint format until the backend uses them.
type QwenVisionProjector struct {
	mu                sync.RWMutex
	residentMu        sync.Mutex
	resident          map[visionDevice]*visionWeights
	raw               *gguf.RawFileHandle
	cfg               qwenVisionGeometry
	patches           [2]qwenVisionLinear
	position          *tensor.Tensor
	preNorm, postNorm *nn.LayerNorm
	blocks            []qwenVisionBlock
	mergeUp, mergeOut qwenVisionLinear
	weights           []*nn.QuantLinear
}

// OpenQwenVisionProjector loads a qwen3vl_merger GGUF for a Qwen3.5-style
// still-image tower. Close releases the mapping and resident weights.
func OpenQwenVisionProjector(path string) (*QwenVisionProjector, error) {
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		return nil, err
	}
	model := &QwenVisionProjector{raw: raw}
	if err := model.load(); err != nil {
		_ = model.Close()
		return nil, err
	}
	return model, nil
}

// Close releases the projector's resident weights and checkpoint mapping.
func (m *QwenVisionProjector) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.raw == nil {
		return nil
	}
	var err error
	for _, weights := range m.resident {
		err = errors.Join(err, weights.close())
	}
	m.resident = nil
	for _, w := range m.weights {
		err = errors.Join(err, w.Close())
	}
	err = errors.Join(err, m.raw.Close())
	m.raw = nil
	return err
}

func (m *QwenVisionProjector) load() error {
	meta := m.raw.Metadata
	if meta["general.architecture"] != "clip" || meta["clip.has_vision_encoder"] != true ||
		meta["clip.projector_type"] != "qwen3vl_merger" {
		return fmt.Errorf("vision: expected a qwen3vl_merger vision GGUF")
	}
	if flags, ok := meta["clip.vision.is_deepstack_layers"].([]any); ok {
		for _, flag := range flags {
			if flag != false {
				return fmt.Errorf("vision: Qwen DeepStack features are unsupported")
			}
		}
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
	cfg := &m.cfg
	cfg.width = number("embedding_length", 0)
	cfg.hidden = number("feed_forward_length", 0)
	cfg.heads = number("attention.head_count", 0)
	cfg.output = number("projection_dim", 0)
	cfg.patch = number("patch_size", 0)
	side, layers, merge := number("image_size", 0), number("block_count", 0), number("spatial_merge_size", 2)
	if err != nil {
		return err
	}
	if merge != 2 || side%cfg.patch != 0 || cfg.width%cfg.heads != 0 || cfg.width/cfg.heads%4 != 0 ||
		cfg.patch > math.MaxInt32/12/cfg.patch || cfg.width > math.MaxInt32/4 || layers > len(m.raw.Tensors)/12 {
		return fmt.Errorf("vision: invalid Qwen vision geometry")
	}
	cfg.grid = side / cfg.patch
	if cfg.grid > math.MaxInt/cfg.grid {
		return fmt.Errorf("vision: Qwen position table exceeds addressable size")
	}
	unit := 2 * cfg.patch
	cfg.minPixels = number("image_min_pixels", 8*unit*unit)
	cfg.maxPixels = number("image_max_pixels", 4096*unit*unit)
	if err != nil {
		return err
	}
	if cfg.maxPixels < cfg.minPixels || cfg.minPixels < unit*unit {
		return fmt.Errorf("vision: inconsistent Qwen image pixel budgets")
	}
	eps, ok := meta["clip.vision.attention.layer_norm_epsilon"].(float32)
	if !ok || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return fmt.Errorf("vision: invalid Qwen layer normalization epsilon")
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

	dense := func(name string, shape tensor.Shape) *tensor.Tensor {
		if err != nil {
			return nil
		}
		q := m.raw.Tensors[name]
		if !q.Shape.Equal(shape) {
			err = fmt.Errorf("vision: %s has shape %v, want %v", name, q.Shape, shape)
			return nil
		}
		var t *tensor.Tensor
		t, err = q.Dequantize()
		return t
	}
	loadLinear := func(name, biasName string, shape tensor.Shape) qwenVisionLinear {
		if err != nil {
			return qwenVisionLinear{}
		}
		q := m.raw.Tensors[name]
		if !q.Shape.Equal(shape) {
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
		var bias *tensor.Tensor
		if biasName != "" {
			bias = dense(biasName, tensor.Shape{out})
		}
		return qwenVisionLinear{name, weight, bias}
	}
	linear := func(prefix string, in, out int) qwenVisionLinear {
		return loadLinear(prefix+".weight", prefix+".bias", tensor.Shape{out, in})
	}
	norm := func(prefix string) *nn.LayerNorm {
		return &nn.LayerNorm{Gamma: dense(prefix+".weight", tensor.Shape{cfg.width}),
			Beta: dense(prefix+".bias", tensor.Shape{cfg.width}), Eps: cfg.eps}
	}
	patchShape := tensor.Shape{cfg.width, 3, cfg.patch, cfg.patch}
	m.patches = [2]qwenVisionLinear{
		loadLinear("v.patch_embd.weight", "", patchShape),
		loadLinear("v.patch_embd.weight.1", "v.patch_embd.bias", patchShape),
	}
	m.position = dense("v.position_embd.weight", tensor.Shape{cfg.grid * cfg.grid, cfg.width})
	if _, present := m.raw.Tensors["v.pre_ln.weight"]; present {
		m.preNorm = norm("v.pre_ln")
	}
	m.postNorm = norm("v.post_ln")
	m.blocks = make([]qwenVisionBlock, layers)
	for i := range m.blocks {
		p := fmt.Sprintf("v.blk.%d.", i)
		m.blocks[i] = qwenVisionBlock{attnNorm: norm(p + "ln1"), ffnNorm: norm(p + "ln2"),
			qkv: linear(p+"attn_qkv", cfg.width, 3*cfg.width), out: linear(p+"attn_out", cfg.width, cfg.width),
			up: linear(p+"ffn_up", cfg.width, cfg.hidden), down: linear(p+"ffn_down", cfg.hidden, cfg.width)}
	}
	m.mergeUp = linear("mm.0", 4*cfg.width, 4*cfg.width)
	m.mergeOut = linear("mm.2", 4*cfg.width, cfg.output)
	return err
}

func qwenVisionOp(ctx *backend.Context, op backend.Op, attrs backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, in, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

func (l qwenVisionLinear) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.weight.Forward(ctx, x)
	if err != nil || l.bias == nil {
		return y, err
	}
	return qwenVisionOp(ctx, backend.OpAdd, nil, y, l.bias)
}

// Project encodes one RGB still image. Rows of the F32 result are ordered
// left to right, then top to bottom on the returned spatial tile grid.
func (m *QwenVisionProjector) Project(ctx *backend.Context, img image.Image) (*tensor.Tensor, image.Point, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.raw == nil || img == nil {
		return nil, image.Point{}, fmt.Errorf("vision: projection needs a live Qwen projector and an image")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Recorder != nil {
		return nil, image.Point{}, fmt.Errorf("vision: Qwen projection requires an eager context")
	}
	c := m.cfg
	size, err := qwenImageSize(img.Bounds().Size(), 2*c.patch, c.minPixels, c.maxPixels)
	if err != nil {
		return nil, image.Point{}, err
	}
	rgb, err := ResizeRGB(img, size)
	if err != nil {
		return nil, image.Point{}, err
	}
	input, coords := qwenPatches(rgb, size, c.patch, c.mean, c.std)
	grid := image.Pt(size.X/c.patch, size.Y/c.patch)
	y, err := m.forward(ctx, input, coords, grid)
	if err != nil {
		return nil, image.Point{}, err
	}
	return y, image.Pt(grid.X/2, grid.Y/2), nil
}
