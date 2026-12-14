package vision

import (
	"cmp"
	"fmt"
	"image"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/tensor"
)

// RTDETR runs an RT-DETR-v2 object detector (transformers'
// RTDetrV2ForObjectDetection) for inference, for example
// ogkalu/comic-text-and-bubble-detector, which finds speech bubbles and text
// on comic pages.
//
// The model is a ResNet-vd bottleneck backbone with a deep stem and
// average-pooled shortcuts, a hybrid encoder (one transformer layer on the
// coarsest level, then top-down and bottom-up fusion with CSP-RepVGG blocks)
// and a decoder that refines boxes through multi-scale deformable attention.
// Every BatchNorm is folded into its convolution when the model is loaded.
//
// Widths, depths, the number of classes, feature levels and sampling points are
// read from the checkpoint. The number of encoder attention heads, queries and
// the offset scale are not stored in the weights; they default to the
// published configuration (8, 300 and 0.5) and can be changed with options.
type RTDETR struct {
	dtype      tensor.Dtype
	cfg        rtdetrConfig
	stem       []rtConv
	stages     [][]rtBottleneck
	inputProj  []rtConv
	aifi       rtEncoderLayer
	lateral    []rtConv
	fpn        []rtCSP
	downsample []rtConv
	pan        []rtCSP
	decProj    []rtConv
	encOutput  rtLinear
	encNorm    rtNorm
	encScore   rtLinear
	encBox     []rtLinear
	queryPos   []rtLinear
	layers     []rtDecoderLayer
	classHead  []rtLinear
	boxHead    [][]rtLinear
	points     int // sampling points per level and head
	heads      int // decoder attention heads
}

type rtdetrConfig struct {
	dtype       tensor.Dtype
	eps         float64 // BatchNorm
	lnEps       float64 // LayerNorm
	encHeads    int
	queries     int
	offsetScale float64
	inputSize   image.Point
}

// RTDETROption configures LoadRTDETR and OpenRTDETR.
type RTDETROption func(*rtdetrConfig)

// WithRTDETRDtype converts the weights to dtype, for example tensor.F64 for a
// reference comparison. The default is float32; Forward expects inputs of
// that dtype.
func WithRTDETRDtype(dtype tensor.Dtype) RTDETROption {
	return func(c *rtdetrConfig) { c.dtype = dtype }
}

// WithRTDETREncoderHeads sets the number of attention heads of the encoder's
// transformer layer. The default is 8.
func WithRTDETREncoderHeads(heads int) RTDETROption {
	return func(c *rtdetrConfig) { c.encHeads = heads }
}

// WithRTDETRQueries sets how many encoder proposals the decoder refines, the
// maximum number of detections. The default is 300.
func WithRTDETRQueries(queries int) RTDETROption {
	return func(c *rtdetrConfig) { c.queries = queries }
}

// WithRTDETROffsetScale sets the decoder's sampling-offset scale
// (decoder_offset_scale). The default is 0.5.
func WithRTDETROffsetScale(scale float64) RTDETROption {
	return func(c *rtdetrConfig) { c.offsetScale = scale }
}

// WithRTDETRInputSize sets the size Detect resizes images to. The default is
// 640×640, the detector's training resolution.
func WithRTDETRInputSize(width, height int) RTDETROption {
	return func(c *rtdetrConfig) { c.inputSize = image.Pt(width, height) }
}

// OpenRTDETR loads an RT-DETR-v2 detector from a safetensors state dict.
func OpenRTDETR(path string, opts ...RTDETROption) (*RTDETR, error) {
	tensors, _, err := safetensors.LoadFile(path)
	if err != nil {
		return nil, fmt.Errorf("vision: OpenRTDETR: %w", err)
	}
	return LoadRTDETR(tensors, opts...)
}

type rtAct int

const (
	rtNone rtAct = iota
	rtReLU
	rtSiLU
)

// rtConv is a convolution with its BatchNorm folded in and an activation.
type rtConv struct {
	w, b        *tensor.Tensor
	stride, pad int
	act         rtAct
}

// rtBottleneck is a ResNet-vd bottleneck: 1×1, 3×3 (strided) and 1×1
// convolutions, with a shortcut that average-pools before a 1×1 projection
// when the block downsamples.
type rtBottleneck struct {
	convs    [3]rtConv
	pool     bool
	shortcut *rtConv
}

type rtLinear struct{ w, b *tensor.Tensor } // w is [in, out]

type rtNorm struct{ g, b *tensor.Tensor }

// rtCSP is a CSP layer: two 1×1 branches, three RepVGG blocks on the first.
type rtCSP struct {
	conv1, conv2 rtConv
	blocks       [][2]rtConv // 3×3 and 1×1 branches, summed then SiLU
	conv3        *rtConv
}

type rtSelfAttention struct{ q, k, v, o rtLinear }

type rtEncoderLayer struct {
	attn         rtSelfAttention
	norm1, norm2 rtNorm
	fc1, fc2     rtLinear
}

type rtDecoderLayer struct {
	attn                rtSelfAttention
	norm1, norm2, norm3 rtNorm
	offsets, weights    rtLinear
	value, output       rtLinear
	fc1, fc2            rtLinear
}

// LoadRTDETR builds a detector from a state dict keyed by the published
// checkpoint's parameter names ("model.backbone.model.embedder.embedder.0.
// convolution.weight", "model.decoder.layers.0.encoder_attn.value_proj.weight",
// ...). Entries such as num_batches_tracked are ignored; missing ones are an
// error.
func LoadRTDETR(tensors map[string]*tensor.Tensor, opts ...RTDETROption) (*RTDETR, error) {
	cfg := rtdetrConfig{dtype: tensor.F32, eps: 1e-5, lnEps: 1e-5, encHeads: 8, queries: 300, offsetScale: 0.5, inputSize: image.Pt(640, 640)}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.dtype != tensor.F32 && cfg.dtype != tensor.F64 {
		return nil, fmt.Errorf("vision: LoadRTDETR: dtype must be float32 or float64, got %v", cfg.dtype)
	}
	if cfg.encHeads < 1 || cfg.queries < 1 || cfg.inputSize.X < 32 || cfg.inputSize.Y < 32 {
		return nil, fmt.Errorf("vision: LoadRTDETR: invalid heads %d, queries %d or input size %v", cfg.encHeads, cfg.queries, cfg.inputSize)
	}
	l := rtLoader{unetLoader: unetLoader{tensors: tensors, cfg: unetConfig{dtype: cfg.dtype, eps: cfg.eps}}}
	m := &RTDETR{dtype: cfg.dtype, cfg: cfg}

	const bb = "model.backbone.model."
	for i := 0; l.has(fmt.Sprintf(bb+"embedder.embedder.%d.convolution.weight", i)); i++ {
		p := fmt.Sprintf(bb+"embedder.embedder.%d.", i)
		stride := 1
		if i == 0 {
			stride = 2
		}
		m.stem = append(m.stem, l.conv(p+"convolution", p+"normalization", stride, rtReLU))
	}
	for s := 0; l.has(fmt.Sprintf(bb+"encoder.stages.%d.layers.0.layer.0.convolution.weight", s)); s++ {
		var blocks []rtBottleneck
		for i := 0; ; i++ {
			p := fmt.Sprintf(bb+"encoder.stages.%d.layers.%d.", s, i)
			if !l.has(p + "layer.0.convolution.weight") {
				break
			}
			stride := 1
			if s > 0 && i == 0 {
				stride = 2
			}
			b := rtBottleneck{convs: [3]rtConv{
				l.conv(p+"layer.0.convolution", p+"layer.0.normalization", 1, rtReLU),
				l.conv(p+"layer.1.convolution", p+"layer.1.normalization", stride, rtReLU),
				l.conv(p+"layer.2.convolution", p+"layer.2.normalization", 1, rtNone),
			}}
			switch {
			case stride == 2:
				b.pool = true
				if l.has(p + "shortcut.1.convolution.weight") {
					c := l.conv(p+"shortcut.1.convolution", p+"shortcut.1.normalization", 1, rtNone)
					b.shortcut = &c
				}
			case l.has(p + "shortcut.convolution.weight"):
				c := l.conv(p+"shortcut.convolution", p+"shortcut.normalization", 1, rtNone)
				b.shortcut = &c
			}
			blocks = append(blocks, b)
		}
		m.stages = append(m.stages, blocks)
	}
	for i := 0; l.has(fmt.Sprintf("model.encoder_input_proj.%d.0.weight", i)); i++ {
		p := fmt.Sprintf("model.encoder_input_proj.%d.", i)
		m.inputProj = append(m.inputProj, l.conv(p+"0", p+"1", 1, rtNone))
	}
	levels := len(m.inputProj)
	if l.err == nil && (levels < 2 || len(m.stem) == 0 || len(m.stages) < levels) {
		l.err = fmt.Errorf("found %d stem convolutions, %d backbone stages and %d feature levels", len(m.stem), len(m.stages), levels)
	}
	const enc = "model.encoder."
	m.aifi = l.encoderLayer(enc + "encoder.0.layers.0.")
	if l.has(enc + "encoder.0.layers.1.fc1.weight") {
		l.fail("more than one encoder transformer layer is not supported")
	}
	for i := 0; i < levels-1; i++ {
		m.lateral = append(m.lateral, l.conv(fmt.Sprintf(enc+"lateral_convs.%d.conv", i), fmt.Sprintf(enc+"lateral_convs.%d.norm", i), 1, rtSiLU))
		m.fpn = append(m.fpn, l.csp(fmt.Sprintf(enc+"fpn_blocks.%d.", i)))
		m.downsample = append(m.downsample, l.conv(fmt.Sprintf(enc+"downsample_convs.%d.conv", i), fmt.Sprintf(enc+"downsample_convs.%d.norm", i), 2, rtSiLU))
		m.pan = append(m.pan, l.csp(fmt.Sprintf(enc+"pan_blocks.%d.", i)))
	}
	for i := 0; l.has(fmt.Sprintf("model.decoder_input_proj.%d.0.weight", i)); i++ {
		p := fmt.Sprintf("model.decoder_input_proj.%d.", i)
		m.decProj = append(m.decProj, l.conv(p+"0", p+"1", 1, rtNone))
	}
	if l.err == nil && len(m.decProj) != levels {
		l.err = fmt.Errorf("%d decoder input projections for %d feature levels; extra strided levels are not supported", len(m.decProj), levels)
	}
	m.encOutput, m.encNorm = l.linear("model.enc_output.0"), l.norm("model.enc_output.1")
	m.encScore = l.linear("model.enc_score_head")
	m.encBox = l.mlp("model.enc_bbox_head.layers.")
	m.queryPos = l.mlp("model.decoder.query_pos_head.layers.")
	for i := 0; l.has(fmt.Sprintf("model.decoder.layers.%d.fc1.weight", i)); i++ {
		p := fmt.Sprintf("model.decoder.layers.%d.", i)
		m.layers = append(m.layers, rtDecoderLayer{
			attn:    l.selfAttention(p + "self_attn."),
			norm1:   l.norm(p + "self_attn_layer_norm"),
			offsets: l.linear(p + "encoder_attn.sampling_offsets"),
			weights: l.linear(p + "encoder_attn.attention_weights"),
			value:   l.linear(p + "encoder_attn.value_proj"),
			output:  l.linear(p + "encoder_attn.output_proj"),
			norm2:   l.norm(p + "encoder_attn_layer_norm"),
			fc1:     l.linear(p + "fc1"),
			fc2:     l.linear(p + "fc2"),
			norm3:   l.norm(p + "final_layer_norm"),
		})
		m.classHead = append(m.classHead, l.linear(fmt.Sprintf("model.decoder.class_embed.%d", i)))
		m.boxHead = append(m.boxHead, l.mlp(fmt.Sprintf("model.decoder.bbox_embed.%d.layers.", i)))
		if scale := l.tensors[p+"encoder_attn.n_points_scale"]; scale != nil && i == 0 {
			m.points = scale.Numel() / levels
		}
	}
	if l.err == nil {
		if len(m.layers) == 0 {
			l.err = fmt.Errorf("no decoder layers")
		} else if m.points < 1 {
			l.err = fmt.Errorf("model.decoder.layers.0.encoder_attn.n_points_scale is missing or shorter than the %d levels", levels)
		} else {
			weights := m.layers[0].weights.b.Numel()
			m.heads = weights / (levels * m.points)
			d := m.layers[0].value.b.Numel()
			if m.heads < 1 || m.heads*levels*m.points != weights || d%m.heads != 0 || m.layers[0].offsets.b.Numel() != 2*weights {
				l.err = fmt.Errorf("deformable attention sizes do not match %d levels × %d points", levels, m.points)
			} else if d%cfg.encHeads != 0 {
				l.err = fmt.Errorf("encoder width %d is not divisible by %d heads", d, cfg.encHeads)
			}
		}
	}
	if l.err != nil {
		return nil, fmt.Errorf("vision: LoadRTDETR: %w", l.err)
	}
	return m, nil
}

// Classes is the number of object classes.
func (m *RTDETR) Classes() int { return m.encScore.b.Numel() }

// Forward maps normalized images pixels[1,3,H,W] (RGB scaled to [0, 1], no
// mean or standard deviation normalization) to class logits [1,Queries,Classes]
// and boxes [1,Queries,4] as (centre x, centre y, width, height) relative to
// the image. H and W must be multiples of 32. Apply a sigmoid to the logits for
// per-class scores.
func (m *RTDETR) Forward(ctx *backend.Context, pixels *tensor.Tensor) (logits, boxes *tensor.Tensor, err error) {
	if pixels.Ndim() != 4 || pixels.Shape()[0] != 1 || pixels.Shape()[1] != 3 || pixels.Dtype() != m.dtype {
		return nil, nil, fmt.Errorf("vision: RTDETR.Forward wants %v pixels[1,3,H,W], got %v %v", m.dtype, pixels.Dtype(), pixels.Shape())
	}
	if pixels.Shape()[2]%32 != 0 || pixels.Shape()[3]%32 != 0 {
		return nil, nil, fmt.Errorf("vision: RTDETR.Forward needs height and width divisible by 32, got %v", pixels.Shape())
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	r := &rtRun{ctx: ctx}
	if ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		r.fused, _ = ctx.Backend.(interface {
			Conv2DReLU(*backend.Context, []*tensor.Tensor, backend.ConvAttrs) (*tensor.Tensor, bool, error)
		})
	}
	features := m.backbone(r, pixels)
	if r.err != nil {
		return nil, nil, r.err
	}
	maps := m.encode(r, features)
	logits, boxes = m.decode(r, maps)
	if r.err != nil {
		return nil, nil, r.err
	}
	return logits, boxes, nil
}

// backbone returns the projected features of the last len(inputProj) stages.
func (m *RTDETR) backbone(r *rtRun, x *tensor.Tensor) []*tensor.Tensor {
	for _, c := range m.stem {
		x = r.conv(c, x)
	}
	x = r.op(backend.OpMaxPool2D, backend.PoolAttrs{Kernel: 3, Stride: 2, Pad: 1}, x)
	var outs []*tensor.Tensor
	for _, stage := range m.stages {
		for _, b := range stage {
			x = r.bottleneck(b, x)
		}
		outs = append(outs, x)
	}
	if r.err != nil {
		return nil
	}
	outs = outs[len(outs)-len(m.inputProj):]
	for i, c := range m.inputProj {
		outs[i] = r.conv(c, outs[i])
	}
	return outs
}

// encode runs the transformer layer on the coarsest level, then the top-down
// (FPN) and bottom-up (PAN) fusion.
func (m *RTDETR) encode(r *rtRun, f []*tensor.Tensor) []*tensor.Tensor {
	if r.err != nil {
		return nil
	}
	last := len(f) - 1
	f[last] = m.aifiForward(r, f[last])
	fpn := []*tensor.Tensor{f[last]}
	for i := range m.lateral {
		top := r.conv(m.lateral[i], fpn[len(fpn)-1])
		fpn[len(fpn)-1] = top
		skip := f[last-1-i]
		if r.err != nil {
			return nil
		}
		up := r.op(backend.OpUpsample2D, backend.UpsampleAttrs{OutH: 2 * top.Shape()[2], OutW: 2 * top.Shape()[3]}, top)
		fpn = append(fpn, r.csp(m.fpn[i], r.concat(up, skip)))
	}
	slices.Reverse(fpn)
	pan := []*tensor.Tensor{fpn[0]}
	for i := range m.downsample {
		down := r.conv(m.downsample[i], pan[len(pan)-1])
		pan = append(pan, r.csp(m.pan[i], r.concat(down, fpn[i+1])))
	}
	return pan
}

func (m *RTDETR) aifiForward(r *rtRun, x *tensor.Tensor) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	c, h, w := x.Shape()[1], x.Shape()[2], x.Shape()[3]
	seq := r.toRows(x) // [h*w, c]
	pos := sinePosition(h, w, c, m.dtype)
	l := m.aifi
	qk := r.add(seq, pos)
	attn := r.linear(l.attn.o, r.op(backend.OpMHA, backend.AttnAttrs{Heads: m.cfg.encHeads},
		r.linear(l.attn.q, qk), r.linear(l.attn.k, qk), r.linear(l.attn.v, seq)))
	seq = r.norm(l.norm1, r.add(seq, attn), m.cfg.lnEps)
	ffn := r.linear(l.fc2, r.op(backend.OpGELU, nil, r.linear(l.fc1, seq)))
	seq = r.norm(l.norm2, r.add(seq, ffn), m.cfg.lnEps)
	return r.fromRows(seq, h, w)
}

// rtLevel is one flattened feature level of the decoder's memory.
type rtLevel struct{ h, w, start int }

func (m *RTDETR) decode(r *rtRun, maps []*tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	if r.err != nil {
		return nil, nil
	}
	var rows []*tensor.Tensor
	var levels []rtLevel
	total := 0
	for i, x := range maps {
		x = r.conv(m.decProj[i], x)
		if r.err != nil {
			return nil, nil
		}
		levels = append(levels, rtLevel{h: x.Shape()[2], w: x.Shape()[3], start: total})
		total += x.Shape()[2] * x.Shape()[3]
		rows = append(rows, r.toRows(x))
	}
	source := r.op(backend.OpConcat, backend.ConcatAttrs{Axis: 0}, rows...) // [S, d]
	if r.err != nil {
		return nil, nil
	}
	d := source.Shape()[1]
	anchors, valid := rtAnchors(levels, m.dtype)
	memory := r.scaleRows(source, valid)
	memory = r.norm(m.encNorm, r.linear(m.encOutput, memory), m.cfg.lnEps)
	scores := hostValues(r.linear(m.encScore, memory))
	coords := hostValues(r.add(r.mlp(m.encBox, memory), anchors))
	if r.err != nil {
		return nil, nil
	}
	classes := m.Classes()
	queries := min(m.cfg.queries, total)
	order := make([]int, total)
	best := make([]float64, total)
	for i := range order {
		order[i] = i
		best[i] = slices.Max(scores[i*classes : (i+1)*classes])
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(best[b], best[a]) })
	order = order[:queries]
	memRows := hostValues(memory)
	target := make([]float64, queries*d)
	ref := make([]float64, queries*4)
	for q, i := range order {
		copy(target[q*d:(q+1)*d], memRows[i*d:(i+1)*d])
		for j := range 4 {
			ref[q*4+j] = sigmoid(coords[i*4+j])
		}
	}
	hidden := rtTensor(m.dtype, tensor.Shape{queries, d}, target)
	values := make([]*tensor.Tensor, len(m.layers))
	for i, layer := range m.layers {
		values[i] = r.linear(layer.value, source)
	}
	var logits *tensor.Tensor
	for i, layer := range m.layers {
		refT := rtTensor(m.dtype, tensor.Shape{queries, 4}, ref)
		pos := r.mlp(m.queryPos, refT)
		hidden = m.decoderLayer(r, layer, hidden, pos, values[i], ref, levels)
		delta := hostValues(r.mlp(m.boxHead[i], hidden))
		if r.err != nil {
			return nil, nil
		}
		for j := range ref {
			ref[j] = sigmoid(delta[j] + inverseSigmoid(ref[j]))
		}
		if i == len(m.layers)-1 {
			logits = r.linear(m.classHead[i], hidden)
		}
	}
	if r.err != nil {
		return nil, nil
	}
	logits = r.reshape(logits, tensor.Shape{1, queries, classes})
	return logits, rtTensor(m.dtype, tensor.Shape{1, queries, 4}, ref)
}

func (m *RTDETR) decoderLayer(r *rtRun, l rtDecoderLayer, h, pos, value *tensor.Tensor, ref []float64, levels []rtLevel) *tensor.Tensor {
	qk := r.add(h, pos)
	attn := r.linear(l.attn.o, r.op(backend.OpMHA, backend.AttnAttrs{Heads: m.heads},
		r.linear(l.attn.q, qk), r.linear(l.attn.k, qk), r.linear(l.attn.v, h)))
	h = r.norm(l.norm1, r.add(h, attn), m.cfg.lnEps)
	cross := r.linear(l.output, m.deformable(r, l, r.add(h, pos), value, ref, levels))
	h = r.norm(l.norm2, r.add(h, cross), m.cfg.lnEps)
	ffn := r.linear(l.fc2, r.op(backend.OpReLU, nil, r.linear(l.fc1, h)))
	return r.norm(l.norm3, r.add(h, ffn), m.cfg.lnEps)
}

// deformable is RT-DETR-v2's multi-scale deformable attention: every query
// and head samples points per level around its reference box, offset by up to
// half the box size scaled by offsetScale, and mixes them with softmax
// weights. Sampling is backend.OpGridSample with align_corners=False.
func (m *RTDETR) deformable(r *rtRun, l rtDecoderLayer, query, value *tensor.Tensor, ref []float64, levels []rtLevel) *tensor.Tensor {
	offsets := hostValues(r.linear(l.offsets, query))
	logits := r.linear(l.weights, query)
	if r.err != nil {
		return nil
	}
	queries, heads, points, nl := query.Shape()[0], m.heads, m.points, len(levels)
	lp := nl * points
	weights := hostValues(r.op(backend.OpSoftmax, nil, r.reshape(logits, tensor.Shape{queries * heads, lp})))
	if r.err != nil {
		return nil
	}
	d := value.Shape()[1]
	hd := d / heads
	out := make([]float64, queries*d)
	for li, lv := range levels {
		// value rows of this level → [heads, hd, h, w]
		rows, err := value.Slice(0, lv.start, lv.start+lv.h*lv.w)
		if err != nil {
			r.fail(err)
			return nil
		}
		planes := r.permute(r.reshape(rows.Contiguous(), tensor.Shape{lv.h, lv.w, heads, hd}), 2, 3, 0, 1)
		grid := make([]float64, heads*queries*points*2)
		for q := range queries {
			cx, cy, bw, bh := ref[q*4], ref[q*4+1], ref[q*4+2], ref[q*4+3]
			for hh := range heads {
				for p := range points {
					o := ((q*heads+hh)*lp + li*points + p) * 2
					scale := m.cfg.offsetScale / float64(points)
					x := cx + offsets[o]*scale*bw
					y := cy + offsets[o+1]*scale*bh
					g := ((hh*queries+q)*points + p) * 2
					grid[g], grid[g+1] = 2*x-1, 2*y-1
				}
			}
		}
		sampled := r.op(backend.OpGridSample, backend.GridSampleAttrs{},
			planes, rtTensor(m.dtype, tensor.Shape{heads, queries, points, 2}, grid)) // [heads, hd, queries, points]
		if r.err != nil {
			return nil
		}
		sampled = sampled.Contiguous()
		levelWeights := weights[li*points:]
		if sampled.Dtype() == tensor.F32 {
			mixRTDETRSamples(out, sampled.Storage().F32(), levelWeights, queries, heads, hd, points, lp)
		} else {
			mixRTDETRSamples(out, sampled.Storage().F64(), levelWeights, queries, heads, hd, points, lp)
		}
	}
	return rtTensor(m.dtype, tensor.Shape{queries, d}, out)
}

// mixRTDETRSamples widens each sampled value as it is consumed, keeping the
// original point order and FP64 reduction without copying the feature map.
func mixRTDETRSamples[T float32 | float64](out []float64, sampled []T, weights []float64,
	queries, heads, headWidth, points, levelPoints int,
) {
	channels := heads * headWidth
	for c := range channels {
		head := c / headWidth
		for q := range queries {
			src := sampled[(c*queries+q)*points:][:points]
			wts := weights[(q*heads+head)*levelPoints:][:points]
			var sum float64
			for p, v := range src {
				sum += float64(v) * wts[p]
			}
			out[q*channels+c] += sum
		}
	}
}

// Detection is one object found by RTDETR.Detect.
type Detection struct {
	Class int     // index into the model's classes
	Score float64 // sigmoid probability of Class
	// Box is the bounding box in source-image pixels: Min is the top-left
	// corner and Max the bottom-right one, not clipped to the image.
	Box [4]float64 // x0, y0, x1, y1
}

// Detect resizes img bilinearly to the model's input size, runs Forward and
// returns the highest-scoring (query, class) pairs above threshold, up to
// the number of decoder queries, as in transformers' post_process_object_detection.
//
// The resize has no antialiasing, unlike the PIL resize in transformers'
// image processor, so large pages give slightly different scores; images
// already at the input size (640×640 by default) are not resampled.
func (m *RTDETR) Detect(ctx *backend.Context, img image.Image, threshold float64) ([]Detection, error) {
	b := img.Bounds()
	if b.Empty() {
		return nil, fmt.Errorf("vision: RTDETR.Detect: empty image")
	}
	size := m.cfg.inputSize
	rgb := resizeRTDETRImage(img, size).Cast(m.dtype)
	logits, boxes, err := m.Forward(ctx, rgb)
	if err != nil {
		return nil, err
	}
	lv, bv := hostValues(logits), hostValues(boxes)
	classes := m.Classes()
	sx, sy := float64(b.Dx()), float64(b.Dy())
	var out []Detection
	for i, l := range lv {
		score := sigmoid(l)
		if !(score > threshold) {
			continue
		}
		q := i / classes
		cx, cy, w, h := bv[q*4], bv[q*4+1], bv[q*4+2], bv[q*4+3]
		out = append(out, Detection{Class: i % classes, Score: score, Box: [4]float64{
			float64(b.Min.X) + (cx-w/2)*sx, float64(b.Min.Y) + (cy-h/2)*sy,
			float64(b.Min.X) + (cx+w/2)*sx, float64(b.Min.Y) + (cy+h/2)*sy,
		}})
	}
	slices.SortStableFunc(out, func(a, b Detection) int { return cmp.Compare(b.Score, a.Score) })
	return out[:min(len(out), logits.Shape()[1])], nil
}

// resizeRTDETRImage scales img to size with bilinear interpolation (half-pixel
// centres, no antialiasing) and returns pixels [1,3,H,W] in [0, 1] as float32.
func resizeRTDETRImage(img image.Image, size image.Point) *tensor.Tensor {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	src := make([]float32, 3*w*h)
	for y := range h {
		for x := range w {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			src[y*w+x], src[w*h+y*w+x], src[2*w*h+y*w+x] = float32(r>>8)/255, float32(g>>8)/255, float32(bl>>8)/255
		}
	}
	x := tensor.FromFloat32(tensor.Shape{1, 3, h, w}, src)
	if w == size.X && h == size.Y {
		return x
	}
	out, err := backend.Execute(backend.NewContext(), backend.OpUpsample2D, []*tensor.Tensor{x},
		backend.UpsampleAttrs{OutH: size.Y, OutW: size.X, Mode: backend.UpsampleBilinear})
	if err != nil {
		return x // sizes are validated by LoadRTDETR; unreachable
	}
	return out[0]
}

// rtAnchors returns the encoder proposal anchors in logit space and the mask
// of anchors that lie inside (0.01, 0.99) on every coordinate. Invalid
// anchors get the dtype's largest value, as in transformers.
func rtAnchors(levels []rtLevel, dtype tensor.Dtype) (*tensor.Tensor, []float64) {
	total := 0
	for _, lv := range levels {
		total += lv.h * lv.w
	}
	vals := make([]float64, total*4)
	valid := make([]float64, total)
	big := math.MaxFloat64
	if dtype == tensor.F32 {
		big = math.MaxFloat32
	}
	for li, lv := range levels {
		size := 0.05 * math.Pow(2, float64(li))
		if dtype == tensor.F32 {
			size = float64(float32(size))
		}
		for y := range lv.h {
			for x := range lv.w {
				i := lv.start + y*lv.w + x
				a := [4]float64{(float64(x) + 0.5) / float64(lv.w), (float64(y) + 0.5) / float64(lv.h), size, size}
				ok := true
				for _, v := range a {
					ok = ok && v > 0.01 && v < 0.99
				}
				for j, v := range a {
					if ok {
						vals[i*4+j] = math.Log(v / (1 - v))
					} else {
						vals[i*4+j] = big
					}
				}
				if ok {
					valid[i] = 1
				}
			}
		}
	}
	return rtTensor(dtype, tensor.Shape{total, 4}, vals), valid
}

// sinePosition is the encoder's 2-D sine embedding: [sin y | cos y | sin x | cos x]
// per position, row-major, with temperature 10000.
func sinePosition(h, w, dim int, dtype tensor.Dtype) *tensor.Tensor {
	quarter := dim / 4
	vals := make([]float64, h*w*dim)
	for y := range h {
		for x := range w {
			row := vals[(y*w+x)*dim:]
			for i := range quarter {
				omega := 1 / math.Pow(10000, float64(i)/float64(quarter))
				row[i], row[quarter+i] = math.Sin(float64(y)*omega), math.Cos(float64(y)*omega)
				row[2*quarter+i], row[3*quarter+i] = math.Sin(float64(x)*omega), math.Cos(float64(x)*omega)
			}
		}
	}
	return rtTensor(dtype, tensor.Shape{h * w, dim}, vals)
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// inverseSigmoid is transformers' inverse_sigmoid with eps 1e-5.
func inverseSigmoid(x float64) float64 {
	x = min(max(x, 0), 1)
	return math.Log(max(x, 1e-5) / max(1-x, 1e-5))
}

func rtTensor(dtype tensor.Dtype, shape tensor.Shape, vals []float64) *tensor.Tensor {
	if dtype == tensor.F32 {
		out := tensor.New(tensor.F32, shape)
		dst := out.Storage().F32()
		if len(vals) != len(dst) {
			panic("vision: RTDETR tensor data does not match shape")
		}
		for i, v := range vals {
			dst[i] = float32(v)
		}
		return out
	}
	t := tensor.FromFloat64(shape, vals)
	if dtype != tensor.F64 {
		t = t.Cast(dtype)
	}
	return t
}

// hostValues copies t into a float64 slice (nil stays nil).
func hostValues(t *tensor.Tensor) []float64 {
	if t == nil {
		return nil
	}
	c := t.Contiguous()
	switch c.Dtype() {
	case tensor.F64:
		return slices.Clone(c.Storage().F64()[c.Offset():][:c.Numel()])
	case tensor.F32:
		src := c.Storage().F32()[c.Offset():][:c.Numel()]
		out := make([]float64, len(src))
		for i, v := range src {
			out[i] = float64(v)
		}
		return out
	default:
		return hostValues(c.Cast(tensor.F64))
	}
}

// rtRun executes ops and keeps the first error, so the model code reads as a
// sequence of layers. Every method returns nil once an error is recorded.
type rtRun struct {
	ctx   *backend.Context
	fused interface {
		Conv2DReLU(*backend.Context, []*tensor.Tensor, backend.ConvAttrs) (*tensor.Tensor, bool, error)
	}
	err error
}

func (r *rtRun) fail(err error) {
	if r.err == nil {
		r.err = fmt.Errorf("vision: RTDETR: %w", err)
	}
}

func (r *rtRun) op(op backend.Op, attrs backend.Attrs, in ...*tensor.Tensor) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	out, err := backend.Execute(r.ctx, op, in, attrs)
	if err != nil {
		r.fail(fmt.Errorf("%v: %w", op, err))
		return nil
	}
	return out[0]
}

func (r *rtRun) add(a, b *tensor.Tensor) *tensor.Tensor { return r.op(backend.OpAdd, nil, a, b) }

func (r *rtRun) concat(a, b *tensor.Tensor) *tensor.Tensor {
	return r.op(backend.OpConcat, backend.ConcatAttrs{Axis: 1}, a, b)
}

func (r *rtRun) reshape(t *tensor.Tensor, shape tensor.Shape) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	out, err := t.Contiguous().Reshape(shape)
	if err != nil {
		r.fail(err)
		return nil
	}
	return out
}

func (r *rtRun) permute(t *tensor.Tensor, perm ...int) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	out, err := t.Permute(perm...)
	if err != nil {
		r.fail(err)
		return nil
	}
	return out.Contiguous()
}

// toRows flattens x[1,C,H,W] into rows [H*W, C].
func (r *rtRun) toRows(x *tensor.Tensor) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	c, h, w := x.Shape()[1], x.Shape()[2], x.Shape()[3]
	return r.permute(r.reshape(x, tensor.Shape{c, h * w}), 1, 0)
}

// fromRows is the inverse of toRows.
func (r *rtRun) fromRows(x *tensor.Tensor, h, w int) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	c := x.Shape()[1]
	return r.reshape(r.permute(x, 1, 0), tensor.Shape{1, c, h, w})
}

// scaleRows multiplies row i of x by s[i].
func (r *rtRun) scaleRows(x *tensor.Tensor, s []float64) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	n, d := x.Shape()[0], x.Shape()[1]
	vals := hostValues(x)
	for i := range n {
		if s[i] != 1 {
			for j := range d {
				vals[i*d+j] *= s[i]
			}
		}
	}
	return rtTensor(x.Dtype(), x.Shape(), vals)
}

func (r *rtRun) linear(l rtLinear, x *tensor.Tensor) *tensor.Tensor {
	return r.op(backend.OpAddBias, nil, r.op(backend.OpMatMul, nil, x, l.w), l.b)
}

// mlp applies linear layers with ReLU between them.
func (r *rtRun) mlp(layers []rtLinear, x *tensor.Tensor) *tensor.Tensor {
	for i, l := range layers {
		x = r.linear(l, x)
		if i < len(layers)-1 {
			x = r.op(backend.OpReLU, nil, x)
		}
	}
	return x
}

func (r *rtRun) norm(n rtNorm, x *tensor.Tensor, eps float64) *tensor.Tensor {
	return r.op(backend.OpLayerNorm, backend.NormAttrs{Eps: eps}, x, n.g, n.b)
}

func (r *rtRun) conv(c rtConv, x *tensor.Tensor) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	attrs := backend.ConvAttrs{Stride: c.stride, Pad: c.pad}
	if c.act == rtReLU && r.fused != nil {
		out, fused, err := r.fused.Conv2DReLU(r.ctx, []*tensor.Tensor{x, c.w, c.b}, attrs)
		if err != nil {
			r.fail(fmt.Errorf("fused convolution: %w", err))
			return nil
		}
		if fused {
			return out
		}
	}
	x = r.op(backend.OpConv2D, attrs, x, c.w, c.b)
	switch c.act {
	case rtReLU:
		return r.op(backend.OpReLU, nil, x)
	case rtSiLU:
		return r.op(backend.OpSiLU, nil, x)
	}
	return x
}

func (r *rtRun) bottleneck(b rtBottleneck, x *tensor.Tensor) *tensor.Tensor {
	h := x
	for _, c := range b.convs {
		h = r.conv(c, h)
	}
	short := x
	if b.pool {
		if r.err == nil && (x.Shape()[2]%2 != 0 || x.Shape()[3]%2 != 0) {
			r.fail(fmt.Errorf("shortcut pooling needs even sizes, got %v", x.Shape()))
		}
		short = r.op(backend.OpAvgPool2D, backend.PoolAttrs{Kernel: 2, Stride: 2}, short)
	}
	if b.shortcut != nil {
		short = r.conv(*b.shortcut, short)
	}
	return r.op(backend.OpReLU, nil, r.add(h, short))
}

func (r *rtRun) csp(c rtCSP, x *tensor.Tensor) *tensor.Tensor {
	h := r.conv(c.conv1, x)
	for _, b := range c.blocks {
		h = r.op(backend.OpSiLU, nil, r.add(r.conv(b[0], h), r.conv(b[1], h)))
	}
	h = r.add(h, r.conv(c.conv2, x))
	if c.conv3 != nil {
		h = r.conv(*c.conv3, h)
	}
	return h
}

// rtLoader extends the U-Net loader with the transformer pieces.
type rtLoader struct{ unetLoader }

func (l *rtLoader) fail(msg string) {
	if l.err == nil {
		l.err = fmt.Errorf("%s", msg)
	}
}

// conv folds BatchNorm bn into the bias-free convolution conv; the padding is
// half the kernel size.
func (l *rtLoader) conv(conv, bn string, stride int, act rtAct) rtConv {
	c := l.convBN(conv, bn, stride, 0, false)
	if l.err != nil {
		return rtConv{}
	}
	return rtConv{w: c.w, b: c.b, stride: stride, pad: c.w.Shape()[2] / 2, act: act}
}

func (l *rtLoader) linear(prefix string) rtLinear {
	w, b := l.get(prefix+".weight"), l.get(prefix+".bias")
	if l.err != nil {
		return rtLinear{}
	}
	if w.Ndim() != 2 || b.Ndim() != 1 || b.Shape()[0] != w.Shape()[0] {
		l.err = fmt.Errorf("%s: weight %v and bias %v do not form a linear layer", prefix, w.Shape(), b.Shape())
		return rtLinear{}
	}
	wt, err := l.cast(w).Transpose(0, 1)
	if err != nil {
		l.err = err
		return rtLinear{}
	}
	return rtLinear{w: wt.Contiguous(), b: l.cast(b)}
}

func (l *rtLoader) mlp(prefix string) []rtLinear {
	var out []rtLinear
	for i := 0; l.has(fmt.Sprintf("%s%d.weight", prefix, i)); i++ {
		out = append(out, l.linear(fmt.Sprintf("%s%d", prefix, i)))
	}
	if len(out) == 0 {
		l.get(prefix + "0.weight") // records the missing entry
	}
	return out
}

func (l *rtLoader) norm(prefix string) rtNorm {
	g, b := l.get(prefix+".weight"), l.get(prefix+".bias")
	if l.err != nil {
		return rtNorm{}
	}
	return rtNorm{g: l.cast(g), b: l.cast(b)}
}

func (l *rtLoader) selfAttention(prefix string) rtSelfAttention {
	return rtSelfAttention{q: l.linear(prefix + "q_proj"), k: l.linear(prefix + "k_proj"),
		v: l.linear(prefix + "v_proj"), o: l.linear(prefix + "out_proj")}
}

func (l *rtLoader) encoderLayer(prefix string) rtEncoderLayer {
	return rtEncoderLayer{
		attn:  l.selfAttention(prefix + "self_attn."),
		norm1: l.norm(prefix + "self_attn_layer_norm"),
		fc1:   l.linear(prefix + "fc1"),
		fc2:   l.linear(prefix + "fc2"),
		norm2: l.norm(prefix + "final_layer_norm"),
	}
}

func (l *rtLoader) csp(prefix string) rtCSP {
	c := rtCSP{
		conv1: l.conv(prefix+"conv1.conv", prefix+"conv1.norm", 1, rtSiLU),
		conv2: l.conv(prefix+"conv2.conv", prefix+"conv2.norm", 1, rtSiLU),
	}
	for i := 0; l.has(fmt.Sprintf("%sbottlenecks.%d.conv1.conv.weight", prefix, i)); i++ {
		p := fmt.Sprintf("%sbottlenecks.%d.", prefix, i)
		c.blocks = append(c.blocks, [2]rtConv{
			l.conv(p+"conv1.conv", p+"conv1.norm", 1, rtNone),
			l.conv(p+"conv2.conv", p+"conv2.norm", 1, rtNone),
		})
	}
	if l.has(prefix + "conv3.conv.weight") {
		c3 := l.conv(prefix+"conv3.conv", prefix+"conv3.norm", 1, rtSiLU)
		c.conv3 = &c3
	}
	return c
}
