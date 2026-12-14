package vision

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// LaMa is the manga checkpoint's Fourier-convolution inpainting generator.
// Weights are immutable after loading; each Inpaint call owns its activations.
type LaMa struct {
	stem          lamaConv
	down          [2]lamaConv
	split         lamaConv
	localChannels int
	blocks        [][2]lamaFFC
	up            [3]lamaConv
	head          lamaConv
}

type lamaConv struct {
	w, b *tensor.Tensor
}

type lamaFFC struct {
	fromLocal, toLocal        lamaConv
	reduce, frequency, expand lamaConv
}

// Inpaint fills binary masked regions in F32 RGB images [N,3,H,W] in [0,1].
// The mask is F32 [N,1,H,W], with one marking a pixel to replace. The input
// is padded symmetrically at the bottom and right to a multiple of eight
// and at least 16×16, and the result preserves unmasked pixels exactly.
func (m *LaMa) Inpaint(ctx *backend.Context, image, mask *tensor.Tensor) (*tensor.Tensor, error) {
	if image == nil || mask == nil || image.Ndim() != 4 || mask.Ndim() != 4 ||
		image.Dtype() != tensor.F32 || mask.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("vision: LaMa.Inpaint wants F32 NCHW image and mask")
	}
	n, h, w := image.Shape()[0], image.Shape()[2], image.Shape()[3]
	if image.Shape()[1] != 3 || !mask.Shape().Equal(tensor.Shape{n, 1, h, w}) || min(n, h, w) <= 0 ||
		max(h, w) > math.MaxInt-7 {
		return nil, fmt.Errorf("vision: LaMa.Inpaint wants nonempty image [N,3,H,W] and mask [N,1,H,W], got %v and %v", image.Shape(), mask.Shape())
	}
	ph, pw := max(16, (h+7)&^7), max(16, (w+7)&^7)
	if n > math.MaxInt/16/ph/pw {
		return nil, fmt.Errorf("vision: LaMa.Inpaint padded image exceeds addressable size")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, fmt.Errorf("vision: LaMa.Inpaint needs a registered backend")
	}
	image, mask = image.Contiguous(), mask.Contiguous()
	rgb, selection := image.Storage().F32(), mask.Storage().F32()
	masked := false
	for i, v := range selection {
		switch v {
		case 0:
		case 1:
			masked = true
		default:
			return nil, fmt.Errorf("vision: LaMa.Inpaint mask element %d is %g; want 0 or 1", i, v)
		}
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, image.Shape())
	values := out.Storage().F32()
	copy(values, rgb)
	if !masked {
		return out, nil
	}

	input := tensor.NewOn(ctx.Device(), tensor.F32, tensor.Shape{n, 4, ph, pw})
	prepareLaMaInput(input.Storage().F32(), rgb, selection, n, h, w, ph, pw)
	prediction, err := m.forward(ctx, input)
	if err != nil {
		return nil, err
	}
	pixels := prediction.Contiguous().Storage().F32()
	parallel.Rows(n*h, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			batch, y := row/h, row%h
			for x, v := range selection[row*w:][:w] {
				if v == 1 {
					for c := range 3 {
						values[((batch*3+c)*h+y)*w+x] = pixels[((batch*3+c)*ph+y)*pw+x]
					}
				}
			}
		}
	})
	return out, nil
}

// symmetricIndices mirrors the boundary including its outer pixel, as in the
// dataset's symmetric padding to the model's spatial multiple.
func symmetricIndices(size, padded int) []int {
	indices := make([]int, padded)
	for i := range indices {
		x := i % (2 * size)
		if x >= size {
			x = 2*size - 1 - x
		}
		indices[i] = x
	}
	return indices
}

func prepareLaMaInput(dst, rgb, mask []float32, n, h, w, ph, pw int) {
	rows, columns := symmetricIndices(h, ph), symmetricIndices(w, pw)
	parallel.Rows(n*ph, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			batch, y := row/ph, row%ph
			sourceY := rows[y]
			dest := batch*4*ph*pw + y*pw
			for x, sourceX := range columns {
				v := mask[(batch*h+sourceY)*w+sourceX]
				dst[dest+3*ph*pw+x] = v
				if v == 0 {
					for c := range 3 {
						dst[dest+c*ph*pw+x] = rgb[((batch*3+c)*h+sourceY)*w+sourceX]
					}
				}
			}
		}
	})
}

func (m *LaMa) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	e := lamaEval{ctx: ctx}
	if ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		switch ctx.Backend.Name() {
		case backend.CPU, backend.Metal, backend.Vulkan:
			e.hostElementwise = true
		}
	}
	x = e.convolve(m.stem, e.reflect(x, 3), 1, true)
	for _, down := range m.down {
		x = e.convolve(down, e.reflect(x, 1), 2, true)
	}
	x = e.convolve(m.split, e.reflect(x, 1), 2, true)
	local, global := e.split(x, m.localChannels)
	for i, block := range m.blocks {
		l, g := e.fourierConv(block[0], local, global, m.localChannels)
		l, g = e.fourierConv(block[1], l, g, m.localChannels)
		local = e.add(local, l, false)
		global = e.add(global, g, false)
		if e.err != nil {
			return nil, fmt.Errorf("vision: LaMa residual block %d: %w", i+1, e.err)
		}
	}
	x = e.op(backend.OpConcat, backend.ConcatAttrs{Axis: 1}, local, global)
	a := backend.ConvTranspose2DAttrs{StrideH: 2, StrideW: 2, PadH: 1, PadW: 1, OutputPadH: 1, OutputPadW: 1}
	for _, up := range m.up {
		x = e.op(backend.OpConvTranspose2D, a, x, up.w, up.b)
		x = e.relu(x)
	}
	x = e.op(backend.OpSigmoid, nil, e.convolve(m.head, e.reflect(x, 3), 1, false))
	if e.err != nil {
		return nil, fmt.Errorf("vision: LaMa decoder: %w", e.err)
	}
	return x, nil
}

type lamaEval struct {
	ctx             *backend.Context
	err             error
	hostElementwise bool
}

func (e *lamaEval) op(op backend.Op, attrs backend.Attrs, inputs ...*tensor.Tensor) *tensor.Tensor {
	if e.err != nil {
		return nil
	}
	out, err := backend.Execute(e.ctx, op, inputs, attrs)
	if err != nil {
		e.err = fmt.Errorf("%s: %w", op, err)
		return nil
	}
	return out[0]
}

// These eager backends return host-resident activations. Running the small
// pointwise sums here avoids a GPU submission and two transfers per branch.
func (e *lamaEval) add(a, b *tensor.Tensor, relu bool) *tensor.Tensor {
	if e.err != nil {
		return nil
	}
	if !e.hostElementwise || !a.Shape().Equal(b.Shape()) {
		out := e.op(backend.OpAdd, nil, a, b)
		if relu {
			return e.relu(out)
		}
		return out
	}
	out := tensor.NewOn(e.ctx.Device(), tensor.F32, a.Shape())
	x, y := a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32()
	dst := out.Storage().F32()
	lamaPoints(len(dst), func(lo, hi int) {
		if relu {
			for i := lo; i < hi; i++ {
				dst[i] = max(x[i]+y[i], 0)
			}
		} else {
			for i := lo; i < hi; i++ {
				dst[i] = x[i] + y[i]
			}
		}
	})
	return out
}

// relu consumes a private, newly produced activation.
func (e *lamaEval) relu(x *tensor.Tensor) *tensor.Tensor {
	if e.err != nil {
		return nil
	}
	if !e.hostElementwise {
		return e.op(backend.OpReLU, nil, x)
	}
	out := x.Contiguous()
	data := out.Storage().F32()
	lamaPoints(len(data), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			data[i] = max(data[i], 0)
		}
	})
	return out
}

func lamaPoints(count int, run func(lo, hi int)) {
	const chunk = 8192
	if count < 4*chunk {
		run(0, count)
		return
	}
	parallel.Rows(1+(count-1)/chunk, func(lo, hi int) {
		run(lo*chunk, min(count, hi*chunk))
	})
}

func (e *lamaEval) reflect(x *tensor.Tensor, pad int) *tensor.Tensor {
	return e.op(backend.OpReflectPad2D, backend.ReflectPad2DAttrs{Left: pad, Right: pad, Top: pad, Bottom: pad}, x)
}

func (e *lamaEval) convolve(c lamaConv, x *tensor.Tensor, stride int, relu bool) *tensor.Tensor {
	if e.err != nil {
		return nil
	}
	a := backend.ConvAttrs{Stride: stride}
	in := []*tensor.Tensor{x, c.w}
	if c.b != nil {
		in = append(in, c.b)
	}
	if relu {
		if fuser, ok := e.ctx.Backend.(interface {
			Conv2DReLU(*backend.Context, []*tensor.Tensor, backend.ConvAttrs) (*tensor.Tensor, bool, error)
		}); ok {
			out, used, err := fuser.Conv2DReLU(e.ctx, in, a)
			if err != nil {
				e.err = err
				return nil
			}
			if used {
				return out
			}
		}
	}
	y := e.op(backend.OpConv2D, a, in...)
	if relu {
		y = e.op(backend.OpReLU, nil, y)
	}
	return y
}

func (e *lamaEval) split(x *tensor.Tensor, local int) (*tensor.Tensor, *tensor.Tensor) {
	if e.err != nil {
		return nil, nil
	}
	l, err := x.Slice(1, 0, local)
	if err != nil {
		e.err = err
		return nil, nil
	}
	g, err := x.Slice(1, local, x.Shape()[1])
	if err != nil {
		e.err = err
		return nil, nil
	}
	return l, g
}

func (e *lamaEval) fourierConv(layer lamaFFC, local, global *tensor.Tensor, localChannels int) (*tensor.Tensor, *tensor.Tensor) {
	spatial := e.convolve(layer.fromLocal, e.reflect(local, 1), 1, false)
	l, g := e.split(spatial, localChannels)
	l = e.add(l, e.convolve(layer.toLocal, e.reflect(global, 1), 1, false), true)
	g = e.add(g, e.spectral(layer, global), true)
	return l, g
}

func (e *lamaEval) spectral(layer lamaFFC, x *tensor.Tensor) *tensor.Tensor {
	x = e.convolve(layer.reduce, x, 1, true)
	if e.err != nil {
		return nil
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	half := w/2 + 1
	spectrum := e.op(backend.OpRFFT2, backend.FFT2Attrs{Norm: backend.FFTOrtho}, x)
	if e.err != nil {
		return nil
	}
	packed, err := spectrum.Permute(0, 1, 4, 2, 3)
	if err == nil {
		packed, err = packed.Contiguous().Reshape(tensor.Shape{n, 2 * c, h, half})
	}
	if err != nil {
		e.err = err
		return nil
	}
	packed = e.convolve(layer.frequency, packed, 1, true)
	if e.err != nil {
		return nil
	}
	spectrum, err = packed.Contiguous().Reshape(tensor.Shape{n, c, 2, h, half})
	if err == nil {
		spectrum, err = spectrum.Permute(0, 1, 3, 4, 2)
	}
	if err != nil {
		e.err = err
		return nil
	}
	y := e.op(backend.OpIRFFT2, backend.FFT2Attrs{Norm: backend.FFTOrtho, Width: w}, spectrum)
	y = e.add(x, y, false)
	return e.convolve(layer.expand, y, 1, false)
}
