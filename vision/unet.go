package vision

import (
	"fmt"
	"runtime"
	"slices"
	"strings"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// UNet runs a segmentation-models-pytorch U-Net with a ResNet-18 or ResNet-34
// encoder for inference: `smp.Unet(encoder_name="resnet18" | "resnet34")` with
// the default batch-normalized decoder and nearest-neighbour upsampling.
//
// The encoder is the torchvision ResNet stem (7×7 stride-2 convolution, BatchNorm,
// ReLU, 3×3 stride-2 max pooling) followed by its residual stages. Each decoder
// block resizes to the next skip connection's size, concatenates that skip, and
// applies two 3×3 convolution + BatchNorm + ReLU layers. A 3×3 convolution maps
// the last decoder block to per-pixel class logits.
//
// Every BatchNorm is folded into the preceding convolution when the model is
// loaded, so inference runs only convolutions, ReLU, max pooling, additions,
// upsampling and concatenation. The folded weights are float32 unless
// [WithUNetDtype] asks for another dtype; float64 checkpoints stay float64.
//
// The encoder depth, the number of residual blocks per stage and the decoder
// widths are read from the checkpoint. Like smp, Forward requires the height and
// width to be multiples of 2^depth.
//
// Forward returns logits and does no preprocessing. Models trained with smp's
// defaults expect RGB scaled to [0, 1] and normalized with the ImageNet mean
// (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). For a
// binary mask, apply a sigmoid to the logits or threshold them at 0.
type UNet struct {
	stem    unetConv
	stages  [][]unetBlock // stages[i] = encoder.layer{i+1}
	decoder [][2]unetConv // decoder.blocks[i].conv1, conv2
	head    unetConv
}

// unetConv is a convolution with its BatchNorm already folded in.
type unetConv struct {
	w, b        *tensor.Tensor
	stride, pad int
	relu        bool
}

// unetBlock is a torchvision BasicBlock: two 3×3 convolutions plus a residual,
// with an optional 1×1 strided downsample branch.
type unetBlock struct {
	conv1, conv2 unetConv
	downsample   *unetConv
}

type unetConfig struct {
	dtype tensor.Dtype
	eps   float64
}

// UNetOption configures LoadUNet and OpenUNet.
type UNetOption func(*unetConfig)

// WithUNetDtype converts the folded weights to dtype, for example tensor.F32 for a
// float16 checkpoint. Forward then expects inputs of that dtype.
func WithUNetDtype(dtype tensor.Dtype) UNetOption {
	return func(c *unetConfig) { c.dtype = dtype }
}

// WithUNetBatchNormEps sets the BatchNorm epsilon used when folding. The default
// is PyTorch's 1e-5.
func WithUNetBatchNormEps(eps float64) UNetOption {
	return func(c *unetConfig) { c.eps = eps }
}

// OpenUNet loads a segmentation-models-pytorch U-Net from a safetensors state dict.
func OpenUNet(path string, opts ...UNetOption) (*UNet, error) {
	tensors, _, err := safetensors.LoadFile(path)
	if err != nil {
		return nil, fmt.Errorf("vision: OpenUNet: %w", err)
	}
	return LoadUNet(tensors, opts...)
}

// LoadUNet builds a U-Net from a segmentation-models-pytorch state dict keyed by
// its parameter names ("encoder.conv1.weight", "decoder.blocks.0.conv1.0.weight",
// "segmentation_head.0.weight", ...). Unused entries such as
// num_batches_tracked are ignored; missing ones are an error.
func LoadUNet(tensors map[string]*tensor.Tensor, opts ...UNetOption) (*UNet, error) {
	cfg := unetConfig{eps: 1e-5}
	for _, o := range opts {
		o(&cfg)
	}
	l := unetLoader{tensors: tensors, cfg: cfg}
	u := &UNet{stem: l.convBN("encoder.conv1", "encoder.bn1", 2, 3, true)}
	for stage := 1; l.has(fmt.Sprintf("encoder.layer%d.0.conv1.weight", stage)); stage++ {
		var blocks []unetBlock
		for i := 0; ; i++ {
			p := fmt.Sprintf("encoder.layer%d.%d.", stage, i)
			if !l.has(p + "conv1.weight") {
				break
			}
			stride := 1
			if stage > 1 && i == 0 {
				stride = 2
			}
			b := unetBlock{
				conv1: l.convBN(p+"conv1", p+"bn1", stride, 1, true),
				conv2: l.convBN(p+"conv2", p+"bn2", 1, 1, false),
			}
			if l.has(p + "downsample.0.weight") {
				d := l.convBN(p+"downsample.0", p+"downsample.1", stride, 0, false)
				b.downsample = &d
			}
			blocks = append(blocks, b)
		}
		u.stages = append(u.stages, blocks)
	}
	for i := 0; l.has(fmt.Sprintf("decoder.blocks.%d.conv1.0.weight", i)); i++ {
		p := fmt.Sprintf("decoder.blocks.%d.", i)
		u.decoder = append(u.decoder, [2]unetConv{
			l.convBN(p+"conv1.0", p+"conv1.1", 1, 1, true),
			l.convBN(p+"conv2.0", p+"conv2.1", 1, 1, true),
		})
	}
	headWeight := l.convWeight("segmentation_head.0.weight")
	headBias := l.get("segmentation_head.0.bias")
	if l.err == nil {
		shape := headWeight.Shape()
		if headBias.Ndim() != 1 || headBias.Shape()[0] != shape[0] {
			l.err = fmt.Errorf("segmentation_head.0.bias must have shape [%d], got %v", shape[0], headBias.Shape())
		} else {
			u.head = unetConv{w: l.cast(headWeight), b: l.cast(headBias), stride: 1, pad: shape[2] / 2}
		}
	}
	if l.err != nil {
		return nil, fmt.Errorf("vision: LoadUNet: %w", l.err)
	}
	if len(u.stages) == 0 || len(u.decoder) != len(u.stages)+1 {
		return nil, fmt.Errorf("vision: LoadUNet: %d encoder stages and %d decoder blocks; want n and n+1 (encoder depth n+1)", len(u.stages), len(u.decoder))
	}
	return u, nil
}

// Depth is the encoder depth: the stem plus the residual stages. Inputs must be
// multiples of 2^Depth in height and width.
func (u *UNet) Depth() int { return len(u.stages) + 1 }

// Classes is the number of output channels.
func (u *UNet) Classes() int { return u.head.w.Shape()[0] }

// Forward maps images x[N,3,H,W] to logits [N,Classes,H,W].
func (u *UNet) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Ndim() != 4 || x.Shape()[1] != u.stem.w.Shape()[1] {
		return nil, fmt.Errorf("vision: UNet.Forward wants x[N,%d,H,W], got %v", u.stem.w.Shape()[1], x.Shape())
	}
	if m := 1 << u.Depth(); x.Shape()[2]%m != 0 || x.Shape()[3]%m != 0 {
		return nil, fmt.Errorf("vision: UNet.Forward needs height and width divisible by %d, got %v", m, x.Shape())
	}
	spatialCtx := unetSpatialContext(ctx, x)
	features := []*tensor.Tensor{x}
	h, err := u.stem.forward(ctx, x)
	if err != nil {
		return nil, err
	}
	features = append(features, h)
	for i, stage := range u.stages {
		if i == 0 {
			if h, err = unetExec(spatialCtx, backend.OpMaxPool2D, backend.PoolAttrs{Kernel: 3, Stride: 2, Pad: 1}, h); err != nil {
				return nil, err
			}
		}
		for _, b := range stage {
			if h, err = b.forward(ctx, h); err != nil {
				return nil, err
			}
		}
		features = append(features, h)
	}
	// The decoder starts at the deepest feature and walks back up; every block
	// resizes to the next-shallower feature and concatenates it, except the last,
	// which only resizes to the input size.
	for i, convs := range u.decoder {
		skip := features[len(features)-2-i]
		up, err := unetExec(spatialCtx, backend.OpUpsample2D,
			backend.UpsampleAttrs{OutH: skip.Shape()[2], OutW: skip.Shape()[3], Mode: backend.UpsampleNearest}, h)
		if err != nil {
			return nil, err
		}
		if i < len(u.decoder)-1 {
			cat, err := backend.Execute(ctx, backend.OpConcat, []*tensor.Tensor{up, skip}, backend.ConcatAttrs{Axis: 1})
			if err != nil {
				return nil, err
			}
			up = cat[0]
		}
		if h, err = convs[0].forward(ctx, up); err != nil {
			return nil, err
		}
		if h, err = convs[1].forward(ctx, h); err != nil {
			return nil, err
		}
	}
	return u.head.forward(ctx, h)
}

func unetSpatialContext(ctx *backend.Context, x *tensor.Tensor) *backend.Context {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" || x.Dtype() != tensor.F32 ||
		ctx == nil || ctx.Backend == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() {
		return ctx
	}
	// These cutoffs reflect text-mask measurements with host-resident
	// features on M2 Pro. Keep GPU dispatch for larger image batches.
	shape := x.Shape()
	pixels := shape[0] * shape[2] * shape[3]
	switch ctx.Backend.Name() {
	case backend.Metal:
		if pixels > 96*128 {
			return ctx
		}
	case backend.Vulkan:
		if pixels > 384*512 {
			return ctx
		}
	default:
		return ctx
	}
	if _, ok := backend.Get(backend.CPU); !ok {
		return ctx
	}
	return ctx.WithLayerBackend(backend.CPU, backend.OpUpsample2D, backend.OpMaxPool2D)
}

func (c *unetConv) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, backend.OpConv2D, []*tensor.Tensor{x, c.w, c.b}, backend.ConvAttrs{Stride: c.stride, Pad: c.pad})
	if err != nil {
		return nil, err
	}
	if !c.relu {
		return out[0], nil
	}
	return unetExec(ctx, backend.OpReLU, nil, out[0])
}

func (b *unetBlock) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := b.conv1.forward(ctx, x)
	if err != nil {
		return nil, err
	}
	if h, err = b.conv2.forward(ctx, h); err != nil {
		return nil, err
	}
	identity := x
	if b.downsample != nil {
		if identity, err = b.downsample.forward(ctx, x); err != nil {
			return nil, err
		}
	}
	sum, err := backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{h, identity}, nil)
	if err != nil {
		return nil, err
	}
	return unetExec(ctx, backend.OpReLU, nil, sum[0])
}

func unetExec(ctx *backend.Context, op backend.Op, attrs backend.Attrs, x *tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, []*tensor.Tensor{x}, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// unetLoader reads state-dict entries and records the first missing or
// mis-shaped one, so LoadUNet can report a single error.
type unetLoader struct {
	tensors map[string]*tensor.Tensor
	cfg     unetConfig
	err     error
}

// cast converts t to the requested dtype, or to float32 when none was requested
// and t is not float64, so folding never rounds through a half-precision type.
func (l *unetLoader) cast(t *tensor.Tensor) *tensor.Tensor {
	if t == nil {
		return nil
	}
	dtype := l.cfg.dtype
	if dtype == tensor.Invalid {
		dtype = tensor.F32
		if t.Dtype() == tensor.F64 {
			dtype = tensor.F64
		}
	}
	if t.Dtype() == dtype {
		return t
	}
	return t.Cast(dtype)
}

func (l *unetLoader) has(name string) bool { return l.tensors[name] != nil }

func (l *unetLoader) get(name string) *tensor.Tensor {
	t := l.tensors[name]
	if t == nil && l.err == nil {
		l.err = fmt.Errorf("missing %q (have %d tensors, e.g. %s)", name, len(l.tensors), l.example())
	}
	return t
}

func (l *unetLoader) example() string {
	names := make([]string, 0, len(l.tensors))
	for k := range l.tensors {
		names = append(names, k)
	}
	slices.Sort(names)
	return strings.Join(names[:min(3, len(names))], ", ")
}

func (l *unetLoader) convWeight(name string) *tensor.Tensor {
	w := l.get(name)
	if l.err == nil && (w.Ndim() != 4 || w.Numel() == 0) {
		l.err = fmt.Errorf("%s must be a nonempty [F,C,KH,KW] tensor, got %v", name, w.Shape())
	}
	return w
}

// convBN folds BatchNorm bn into the bias-free convolution conv.
func (l *unetLoader) convBN(conv, bn string, stride, pad int, relu bool) unetConv {
	w := l.convWeight(conv + ".weight")
	gamma, beta := l.get(bn+".weight"), l.get(bn+".bias")
	mean, variance := l.get(bn+".running_mean"), l.get(bn+".running_var")
	if l.err != nil {
		return unetConv{}
	}
	fw, fb, err := nn.FoldBatchNorm(l.cast(w), nil, gamma, beta, mean, variance, l.cfg.eps)
	if err != nil {
		l.err = fmt.Errorf("%s: %w", conv, err)
		return unetConv{}
	}
	return unetConv{w: fw, b: fb, stride: stride, pad: pad, relu: relu}
}
