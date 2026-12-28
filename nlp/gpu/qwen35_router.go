package gpu

import (
	"math"
	"slices"

	"github.com/jxsl13/goai/nlp"
)

const (
	routerWidth      = 2048
	routerExperts    = 256
	routerGroup      = 64
	routerWords      = 2 + routerGroup/4 // FP32 step and minimum, then 64 bytes
	routerPackedSize = routerWidth * routerExperts / routerGroup * routerWords
)

// The dense router is already resident. A failed optional allocation
// leaves its original projection available for every batch size.
func (d *Decoder) packQwenRouters(model *nlp.QuantQwen35) {
	for i := range d.blocks {
		b := &d.blocks[i]
		bank, ok := b.moeBank.(interface{ SupportsPackedRouter() bool })
		if !ok || !bank.SupportsPackedRouter() {
			continue
		}
		packed := packRouter(flat2DT(model.Layers[i].MoE.Router))
		if packed == nil {
			continue
		}
		if codes, err := d.ops.newBuffer(packed); err == nil {
			d.all = append(d.all, codes)
			b.moeRouter = packedRouter{linear: b.moeRouter, codes: codes}
		}
	}
}

// MLX expands 8-bit router groups to FP32 during loading. On the
// Qwen checkpoint the codes span either 255 or 254 intervals. Use that
// observation only to propose a step. Require exact recovery of every
// weight, or leave this entire router on the dense path.
func packRouter(weights []float32) []float32 {
	if len(weights) != routerWidth*routerExperts {
		return nil
	}
	packed := make([]float32, routerPackedSize)
	for i := 0; i < len(weights); i += routerGroup {
		group := weights[i : i+routerGroup]
		low, high := slices.Min(group), slices.Max(group)
		dst := packed[i/routerGroup*routerWords:]
		if !packRouterGroup(dst, group, low, (high-low)/255) && !packRouterGroup(dst, group, low, (high-low)/254) {
			return nil
		}
	}
	return packed
}

func packRouterGroup(dst, group []float32, low, step float32) bool {
	// At most 16 significant bits make multiplication by a byte exact
	// even when Metal fuses the multiply and add. Reject subnormals.
	if !(step >= 0x1p-126 && step <= math.MaxFloat32/256) || math.Float32bits(step)&255 != 0 {
		return false
	}
	dst[0], dst[1] = step, low
	for j := 0; j < routerGroup; j += 4 {
		var word uint32
		for k, v := range group[j : j+4] {
			code := uint32((v-low)/step + 0.5)
			if code > 255 || math.Float32bits(float32(code)*step+low) != math.Float32bits(v) ||
				(v != 0 && math.Float32bits(v)&0x7f800000 == 0) {
				return false
			}
			word |= code << (8 * k)
		}
		dst[2+j/4] = math.Float32frombits(word)
	}
	return true
}

// Keep the original FP32 projection for prefill and other recorders.
type packedRouter struct {
	linear
	codes buffer
}

func (l packedRouter) record(r recorder, x, out buffer, rows int) error {
	if rows == 1 {
		if p, ok := r.(interface {
			PackedRouter(x, weights, out buffer) (bool, error)
		}); ok {
			if used, err := p.PackedRouter(x, l.codes, out); used || err != nil {
				return err
			}
		}
	}
	return l.linear.record(r, x, out, rows)
}
