package nlp

import (
	"fmt"
	"sort"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// LoRAAdapter is a low-rank adapter in llama.cpp's GGUF layout: for each
// adapted weight W [out, in] it holds A [rank, in] and B [out, rank], and the
// adapted weight is W + scale·(Alpha/rank)·B·A, where scale is chosen per
// request. Alpha 0 means a factor of 1 instead of Alpha/rank.
//
// In plain terms, an adapter is a small set of corrections that changes what
// a base model does without a second copy of the model.
type LoRAAdapter struct {
	// Arch is the base model's general.architecture.
	Arch string
	// Alpha is adapter.lora.alpha.
	Alpha float64
	// Pairs maps a base tensor name such as "blk.0.attn_q.weight" to its
	// low-rank factors.
	Pairs map[string]LoRAPair
}

// LoRAPair holds the factors of one adapted weight: A is [rank, in] and B is
// [out, rank], both F32.
type LoRAPair struct {
	// A is the down projection [rank, in] (llama.cpp's lora_a).
	A *tensor.Tensor
	// B is the up projection [out, rank] (llama.cpp's lora_b).
	B *tensor.Tensor
}

// Rank returns the pair's rank.
func (p LoRAPair) Rank() int { return p.A.Shape()[0] }

// Factor returns the multiplier Alpha/rank, or 1 when Alpha is 0, that
// llama.cpp applies to B·A before the per-request scale.
func (a *LoRAAdapter) Factor(rank int) float64 {
	if a.Alpha == 0 {
		return 1
	}
	return a.Alpha / float64(rank)
}

// Names returns the adapted base tensor names in sorted order.
func (a *LoRAAdapter) Names() []string {
	names := make([]string, 0, len(a.Pairs))
	for name := range a.Pairs {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// ReadLoRAGGUF reads an adapter written by llama.cpp's convert_lora_to_gguf.py
// (general.type "adapter", adapter.type "lora"). Its tensors are named
// "<base tensor>.lora_a" and "<base tensor>.lora_b".
func ReadLoRAGGUF(path string) (*LoRAAdapter, error) {
	f, err := gguf.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return LoRAFromGGUF(f.Metadata, f.Tensors)
}

// LoRAFromGGUF builds an adapter from GGUF metadata and tensors, as read by
// gguf.ReadFile. It checks that every A has a matching B of the same rank.
func LoRAFromGGUF(meta map[string]any, tensors map[string]*tensor.Tensor) (*LoRAAdapter, error) {
	if kind, _ := meta["general.type"].(string); kind != "adapter" {
		return nil, fmt.Errorf("nlp: LoRA GGUF has general.type %q, want adapter", kind)
	}
	if kind, _ := meta["adapter.type"].(string); kind != "lora" {
		return nil, fmt.Errorf("nlp: adapter GGUF has adapter.type %q, want lora", kind)
	}
	a := &LoRAAdapter{Pairs: map[string]LoRAPair{}}
	a.Arch, _ = meta["general.architecture"].(string)
	switch alpha := meta["adapter.lora.alpha"].(type) {
	case nil:
	case float32:
		a.Alpha = float64(alpha)
	case float64:
		a.Alpha = alpha
	default:
		return nil, fmt.Errorf("nlp: adapter.lora.alpha has type %T", alpha)
	}
	for name, t := range tensors {
		base, ok := strings.CutSuffix(name, ".lora_a")
		if !ok {
			if _, isB := strings.CutSuffix(name, ".lora_b"); !isB {
				return nil, fmt.Errorf("nlp: LoRA GGUF tensor %q is neither lora_a nor lora_b", name)
			}
			continue
		}
		b := tensors[base+".lora_b"]
		if b == nil {
			return nil, fmt.Errorf("nlp: LoRA GGUF lacks %s.lora_b", base)
		}
		as, bs := t.Shape(), b.Shape()
		if len(as) != 2 || len(bs) != 2 || as[0] != bs[1] || as[0] < 1 {
			return nil, fmt.Errorf("nlp: LoRA %s has A %v and B %v, want [rank, in] and [out, rank]", base, as, bs)
		}
		a.Pairs[base] = LoRAPair{A: t.Contiguous().Cast(tensor.F32), B: b.Contiguous().Cast(tensor.F32)}
	}
	for name := range tensors {
		if base, ok := strings.CutSuffix(name, ".lora_b"); ok {
			if _, found := a.Pairs[base]; !found {
				return nil, fmt.Errorf("nlp: LoRA GGUF lacks %s.lora_a", base)
			}
		}
	}
	if len(a.Pairs) == 0 {
		return nil, fmt.Errorf("nlp: LoRA GGUF has no adapted tensors")
	}
	return a, nil
}

// LoRAToGGUF returns the metadata and tensors of a in llama.cpp's adapter
// layout, ready for gguf.WriteFile.
func LoRAToGGUF(a *LoRAAdapter) (map[string]any, map[string]*tensor.Tensor) {
	meta := map[string]any{
		"general.type":         "adapter",
		"general.architecture": a.Arch,
		"adapter.type":         "lora",
		"adapter.lora.alpha":   float32(a.Alpha),
	}
	tensors := make(map[string]*tensor.Tensor, 2*len(a.Pairs))
	for name, p := range a.Pairs {
		tensors[name+".lora_a"], tensors[name+".lora_b"] = p.A, p.B
	}
	return meta, tensors
}

// Merge adds scale·Factor·B·A to each adapted weight in tensors, the offline
// equivalent of llama.cpp's llama-export-lora. Weights must be [out, in].
func (a *LoRAAdapter) Merge(tensors map[string]*tensor.Tensor, scale float64) error {
	names := a.Names()
	for _, name := range names {
		p := a.Pairs[name]
		w := tensors[name]
		if w == nil {
			return fmt.Errorf("nlp: LoRA adapts %s, which the model lacks", name)
		}
		ws := w.Shape()
		if p.A == nil || p.B == nil {
			return fmt.Errorf("nlp: LoRA %s lacks a factor", name)
		}
		as, bs := p.A.Shape(), p.B.Shape()
		if len(as) != 2 || len(bs) != 2 || as[0] < 1 || as[0] != bs[1] {
			return fmt.Errorf("nlp: LoRA %s has A %v and B %v, want [rank, in] and [out, rank]", name, as, bs)
		}
		if len(ws) != 2 || ws[0] != bs[0] || ws[1] != as[1] {
			return fmt.Errorf("nlp: LoRA %s is [%d, %d], weight is %v", name, bs[0], as[1], ws)
		}
	}
	for _, name := range names {
		p, w := a.Pairs[name], tensors[name]
		rank, in, out := p.Rank(), p.A.Shape()[1], p.B.Shape()[0]
		merged := tensor.New(tensor.F32, tensor.Shape{out, in})
		dst := merged.Storage().F32()
		copy(dst, w.Contiguous().Cast(tensor.F32).Storage().F32())
		av := p.A.Contiguous().Cast(tensor.F32).Storage().F32()
		bv := p.B.Contiguous().Cast(tensor.F32).Storage().F32()
		f := scale * a.Factor(rank)
		row := make([]float64, in)
		for o := range out {
			clear(row)
			for k := range rank {
				bk := f * float64(bv[o*rank+k])
				for i, v := range av[k*in : (k+1)*in] {
					row[i] += bk * float64(v)
				}
			}
			for i, v := range row {
				dst[o*in+i] += float32(v)
			}
		}
		tensors[name] = merged
	}
	return nil
}
