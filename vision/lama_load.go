package vision

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const lamaBatchNormEps = 1e-5

// OpenLaMa loads the manga LaMa FFCResNetGenerator from its safetensors checkpoint.
func OpenLaMa(path string) (*LaMa, error) {
	weights, _, err := safetensors.LoadFile(path)
	if err != nil {
		return nil, fmt.Errorf("vision: OpenLaMa: %w", err)
	}
	return LoadLaMa(weights)
}

// LoadLaMa builds an inference model from the published manga LaMa state dict.
// It folds inference BatchNorm and combines the local-input projections.
func LoadLaMa(weights map[string]*tensor.Tensor) (*LaMa, error) {
	l := lamaLoader{weights: weights, used: make(map[string]bool)}
	stem := weights["model.1.ffc.convl2l.weight"]
	globalNorm := weights["model.4.bn_g.weight"]
	if stem == nil || stem.Ndim() != 4 || stem.Shape()[0] < 1 || stem.Shape()[0] > 128 ||
		globalNorm == nil || globalNorm.Ndim() != 1 {
		return nil, fmt.Errorf("vision: LoadLaMa: invalid stem or bottleneck normalization")
	}
	base := stem.Shape()[0]
	global := globalNorm.Shape()[0]
	local := base*8 - global
	if global < 2 || global%2 != 0 || local < 1 {
		return nil, fmt.Errorf("vision: LoadLaMa: invalid local/global bottleneck widths %d/%d", local, global)
	}

	m := &LaMa{localChannels: local}
	m.stem = l.convBN("model.1.ffc.convl2l", "model.1.bn_l", base, 4, 7, false)
	for i := range m.down {
		p := fmt.Sprintf("model.%d", i+2)
		m.down[i] = l.convBN(p+".ffc.convl2l", p+".bn_l", base<<(i+1), base<<i, 3, false)
	}
	m.split = l.join(
		l.convBN("model.4.ffc.convl2l", "model.4.bn_l", local, base*4, 3, false),
		l.convBN("model.4.ffc.convl2g", "model.4.bn_g", global, base*4, 3, false),
	)

	i := 5
	for l.err == nil {
		p := fmt.Sprintf("model.%d", i)
		if weights[p+".conv1.ffc.convl2l.weight"] == nil {
			break
		}
		m.blocks = append(m.blocks, [2]lamaFFC{
			l.ffc(p+".conv1", local, global),
			l.ffc(p+".conv2", local, global),
		})
		i++
	}
	if len(m.blocks) == 0 && l.err == nil {
		l.err = fmt.Errorf("missing Fourier residual blocks")
	}
	i++ // concatenate the local and global branches
	for stage := range m.up {
		src, dst := base<<(3-stage), base<<(2-stage)
		m.up[stage] = l.transposeBN(fmt.Sprintf("model.%d", i), fmt.Sprintf("model.%d", i+1), src, dst)
		i += 3 // transposed convolution, BatchNorm and ReLU
	}
	m.head = l.conv(fmt.Sprintf("model.%d", i+1), 3, base, 7, true) // after the final reflection pad
	if l.err == nil {
		for _, name := range slices.Sorted(maps.Keys(weights)) {
			if !l.used[name] && !strings.HasSuffix(name, ".num_batches_tracked") {
				l.err = fmt.Errorf("unsupported checkpoint parameter %q", name)
				break
			}
		}
	}
	if l.err != nil {
		return nil, fmt.Errorf("vision: LoadLaMa: %w", l.err)
	}
	return m, nil
}

type lamaLoader struct {
	weights map[string]*tensor.Tensor
	used    map[string]bool
	err     error
}

func (l *lamaLoader) get(name string, shape tensor.Shape) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t := l.weights[name]
	if t == nil {
		l.err = fmt.Errorf("missing %q", name)
		return nil
	}
	if t.Dtype() != tensor.F32 || !t.Shape().Equal(shape) {
		l.err = fmt.Errorf("%s wants f32 %v, got %v %v", name, shape, t.Dtype(), t.Shape())
		return nil
	}
	l.used[name] = true
	return t
}

func (l *lamaLoader) conv(name string, outputs, inputs, kernel int, bias bool) lamaConv {
	w := l.get(name+".weight", tensor.Shape{outputs, inputs, kernel, kernel})
	var b *tensor.Tensor
	if bias {
		b = l.get(name+".bias", tensor.Shape{outputs})
	}
	return lamaConv{w, b}
}

func (l *lamaLoader) fold(c lamaConv, name string, scaleOnly bool) lamaConv {
	if l.err != nil {
		return lamaConv{}
	}
	shape := tensor.Shape{c.w.Shape()[0]}
	gamma := l.get(name+".weight", shape)
	beta := l.get(name+".bias", shape)
	mean := l.get(name+".running_mean", shape)
	variance := l.get(name+".running_var", shape)
	if l.err != nil {
		return lamaConv{}
	}
	if scaleOnly {
		// The other edge into this branch contributes the affine offset.
		beta = tensor.New(tensor.F32, shape)
		mean = beta
	}
	w, b, err := nn.FoldBatchNorm(c.w, c.b, gamma, beta, mean, variance, lamaBatchNormEps)
	if err != nil {
		l.err = fmt.Errorf("%s: %w", name, err)
		return lamaConv{}
	}
	if scaleOnly {
		b = nil
	}
	return lamaConv{w, b}
}

func (l *lamaLoader) convBN(conv, norm string, outputs, inputs, kernel int, scaleOnly bool) lamaConv {
	return l.fold(l.conv(conv, outputs, inputs, kernel, false), norm, scaleOnly)
}

func (l *lamaLoader) transposeBN(conv, norm string, inputs, outputs int) lamaConv {
	w := l.get(conv+".weight", tensor.Shape{inputs, outputs, 3, 3})
	b := l.get(conv+".bias", tensor.Shape{outputs})
	if l.err != nil {
		return lamaConv{}
	}
	// The ordinary folding helper scales the leading, output-channel axis.
	permuted, err := w.Transpose(0, 1)
	if err != nil {
		l.err = err
		return lamaConv{}
	}
	c := l.fold(lamaConv{permuted, b}, norm, false)
	if l.err != nil {
		return lamaConv{}
	}
	restored, err := c.w.Transpose(0, 1)
	if err != nil {
		l.err = err
		return lamaConv{}
	}
	c.w = restored.Contiguous()
	return c
}

func (l *lamaLoader) join(local, global lamaConv) lamaConv {
	if l.err != nil {
		return lamaConv{}
	}
	shape := append(tensor.Shape(nil), local.w.Shape()...)
	shape[0] += global.w.Shape()[0]
	w := tensor.New(tensor.F32, shape)
	copy(w.Storage().F32(), local.w.Contiguous().Storage().F32())
	copy(w.Storage().F32()[local.w.Numel():], global.w.Contiguous().Storage().F32())
	b := tensor.New(tensor.F32, tensor.Shape{shape[0]})
	copy(b.Storage().F32(), local.b.Contiguous().Storage().F32())
	if global.b != nil {
		copy(b.Storage().F32()[local.w.Shape()[0]:], global.b.Contiguous().Storage().F32())
	}
	return lamaConv{w, b}
}

func (l *lamaLoader) ffc(prefix string, local, global int) lamaFFC {
	ffc := prefix + ".ffc."
	localBN, globalBN := prefix+".bn_l", prefix+".bn_g"
	sg := ffc + "convg2g."
	return lamaFFC{
		fromLocal: l.join(
			l.convBN(ffc+"convl2l", localBN, local, local, 3, false),
			l.convBN(ffc+"convl2g", globalBN, global, local, 3, true),
		),
		toLocal:   l.convBN(ffc+"convg2l", localBN, local, global, 3, true),
		reduce:    l.convBN(sg+"conv1.0", sg+"conv1.1", global/2, global, 1, false),
		frequency: l.convBN(sg+"fu.conv_layer", sg+"fu.bn", global, global, 1, false),
		expand:    l.convBN(sg+"conv2", globalBN, global, global/2, 1, false),
	}
}
