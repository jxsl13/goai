//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/tensor"
)

// batchedLlamaF16 is a continuous-batching f16 decoder. Every Decode call advances the WHOLE active
// batch by one token in a single forward, with each concurrent sequence at its OWN position (ragged) —
// the regime that turns bandwidth-bound single-stream decode into high aggregate serving throughput
// (measured ~30× at batch 32 vs batch 1 on GA106; BenchmarkBatchedDecodeThroughput). Sequences may be
// admitted or dropped between steps, so the batch composition can change every call. Per-sequence
// positions come from the paged KV lengths; ragged attention reads each sequence's own KV; greedy
// sampling is the on-device BatchArgmax (only B ints cross back to the host).
//
// This is the f16-resident B4 forward. Correctness is covered by TestBatchedDecodeRaggedPositions
// (ragged, mid-stream admit) and TestA1RealGenerateBatched (synchronous, seq-0 == batch-1 reference).
type batchedLlamaF16 struct {
	dim, heads, kv, hd, vocab int
	maxSeqs, maxLen           int
	eps                       float32
	posDiv                    float64
	emb                       *ResidentB
	fnorm                     *ResidentVec
	outW                      batchProjection
	gatherEmbedding           func([]int32, []float32) error
	int8KV                    bool
	layers                    []*b4Layer
	pools                     []*PagedKVPool
	invDev                    *DeviceF32
}

type b4Layer struct {
	gA, gF                     *ResidentVec
	wq, wk, wv, wo, wg, wu, wd batchProjection
}

type batchProjection interface {
	MatMulF16(*DeviceF16) (*DeviceF16, error)
	MatMulDevice(*DeviceF32) (*DeviceF32, error)
	Free()
}

// batchedLlamaSeq is one in-flight sequence: a paged-KV handle per layer. Its position/length is its KV
// length; RoPE and attention derive the position from it, so sequences at different lengths are handled
// in the same batch without any per-sequence padding.
type batchedLlamaSeq struct {
	kv []*SeqKV
}

// Len returns the sequence's current token count (== its next decode position).
func (s *batchedLlamaSeq) Len() int { return s.kv[0].Len() }

// Release returns the sequence's KV blocks to the pools.
func (s *batchedLlamaSeq) Release() {
	for _, k := range s.kv {
		k.Release()
	}
}

// NewBatchedLlamaF16 uploads m's weights as f16-resident and allocates one paged-KV pool per layer
// sized for up to maxSeqs concurrent sequences of up to maxLen tokens. Supports head widths of 64, 80, 96, 128, and 256.
func (Backend) NewBatchedLlamaF16(m gpudecode.LlamaWeights, maxSeqs, maxLen int) (gpudecode.BatchedLlama, error) {
	d, err := newBatchedLlamaF16(m, maxSeqs, maxLen)
	if err != nil {
		return nil, err
	}
	return d, nil
}

func newBatchedLlamaF16(m gpudecode.LlamaWeights, maxSeqs, maxLen int) (*batchedLlamaF16, error) {
	dim, heads := m.Dim, m.Heads
	kv := m.KVHeads
	if kv == 0 {
		kv = heads
	}
	d, err := newBatchedLlamaGeometry(dim, heads, kv, m.Vocab, maxSeqs, maxLen, len(m.Blocks), m.Eps)
	if err != nil {
		return nil, err
	}
	cast := func(tt *tensor.Tensor) *tensor.Tensor { return tt.Cast(tensor.F32) }
	fail := func(e error) (*batchedLlamaF16, error) { d.Close(); return nil, e }
	if d.emb, err = NewResidentB(cast(m.TokEmb)); err != nil {
		return fail(fmt.Errorf("cuda: emb: %w", err))
	}
	if d.fnorm, err = NewResidentVec(cast(m.Norm)); err != nil {
		return fail(fmt.Errorf("cuda: fnorm: %w", err))
	}
	out, err := NewResidentBF16(cast(m.Out))
	if err != nil {
		return fail(fmt.Errorf("cuda: out: %w", err))
	}
	d.outW = out
	mkW := func(tt *tensor.Tensor) batchProjection {
		if err != nil {
			return nil
		}
		var r *ResidentBF16
		r, err = NewResidentBF16(cast(tt))
		if err != nil {
			return nil
		}
		return r
	}
	mkV := func(tt *tensor.Tensor) *ResidentVec {
		if err != nil {
			return nil
		}
		var r *ResidentVec
		r, err = NewResidentVec(cast(tt))
		return r
	}
	for i, b := range m.Blocks {
		d.layers[i] = &b4Layer{
			gA: mkV(b.AttnNorm), gF: mkV(b.FFNNorm),
			wq: mkW(b.Wq), wk: mkW(b.Wk), wv: mkW(b.Wv), wo: mkW(b.Wo),
			wg: mkW(b.Gate), wu: mkW(b.Up), wd: mkW(b.Down),
		}
		if err != nil {
			return fail(fmt.Errorf("cuda: layer %d weights: %w", i, err))
		}
	}
	if err := d.initKV(maxSeqs, m.RopeBase); err != nil {
		return fail(err)
	}
	return d, nil
}

func newBatchedLlamaGeometry(dim, heads, kv, vocab, maxSeqs, maxLen, layers int, eps float64) (*batchedLlamaF16, error) {
	if dim < 1 || heads < 1 || kv < 1 || dim%heads != 0 || heads%kv != 0 ||
		heads/kv > 8 || vocab < 1 || maxSeqs < 1 || maxLen < 1 || layers < 1 ||
		!(eps > 0) || eps > math.MaxFloat32 {
		return nil, fmt.Errorf("cuda: invalid batched Llama geometry")
	}
	hd := dim / heads
	if !supportedPagedHead(hd) {
		return nil, fmt.Errorf("cuda: batched Llama does not support head dimension %d", hd)
	}
	blocksPerSeq := (maxLen-1)/16 + 1
	if kv > math.MaxInt32/hd/16 || blocksPerSeq > math.MaxInt32/(kv*hd*16) ||
		maxSeqs > math.MaxInt32/(blocksPerSeq*kv*hd*16) || maxSeqs > math.MaxInt32/vocab ||
		maxSeqs > math.MaxInt32/dim {
		return nil, fmt.Errorf("cuda: batched Llama exceeds device indexing limits")
	}
	return &batchedLlamaF16{
		dim: dim, heads: heads, kv: kv, hd: hd, vocab: vocab, eps: float32(eps), maxSeqs: maxSeqs, maxLen: maxLen,
		layers: make([]*b4Layer, layers), pools: make([]*PagedKVPool, layers),
	}, nil
}

func (d *batchedLlamaF16) initKV(maxSeqs int, ropeBase float64) error {
	blocks := maxSeqs * ((d.maxLen-1)/16 + 1)
	for i := range d.pools {
		var err error
		if d.int8KV {
			d.pools[i], err = NewPagedKVPoolI8(blocks, 16, d.kv, d.hd)
		} else {
			d.pools[i], err = NewPagedKVPool(blocks, 16, d.kv*d.hd)
		}
		if err != nil {
			return fmt.Errorf("cuda: layer %d pool: %w", i, err)
		}
	}
	invD, posDiv := backend.RoPEFreqs(d.hd, backend.RoPEAttrs{Base: ropeBase, Heads: d.heads})
	d.posDiv = posDiv
	inv32 := make([]float32, len(invD))
	for i := range inv32 {
		inv32[i] = float32(invD[i])
	}
	var err error
	if d.invDev, err = NewDeviceF32(1, len(inv32)); err != nil {
		return fmt.Errorf("cuda: inverse rotary table: %w", err)
	}
	return d.invDev.UploadF32(inv32)
}

func (d *batchedLlamaF16) Ctx() int { return d.maxLen }

// NewSequence allocates a fresh in-flight sequence (one paged-KV handle per layer).
func (d *batchedLlamaF16) NewSequence() gpudecode.BatchSequence {
	s := &batchedLlamaSeq{kv: make([]*SeqKV, len(d.layers))}
	for li := range d.layers {
		s.kv[li] = d.pools[li].NewSeqKV()
	}
	return s
}

// Close frees all resident weights and KV pools.
func (d *batchedLlamaF16) Close() {
	if d.emb != nil {
		d.emb.Free()
	}
	if d.fnorm != nil {
		d.fnorm.Free()
	}
	if d.outW != nil {
		d.outW.Free()
	}
	if d.invDev != nil {
		d.invDev.Free()
	}
	for _, l := range d.layers {
		if l == nil {
			continue
		}
		for _, v := range []*ResidentVec{l.gA, l.gF} {
			if v != nil {
				v.Free()
			}
		}
		for _, w := range []batchProjection{l.wq, l.wk, l.wv, l.wo, l.wg, l.wu, l.wd} {
			if w != nil {
				w.Free()
			}
		}
	}
	for _, p := range d.pools {
		if p != nil {
			p.Free()
		}
	}
}

// Logits runs one ragged batched decode step and returns the on-device f32 logits [B, vocab]. active[b]
// is the sequence for row b (at position active[b].Len()); toks[b] is its new token. Each sequence
// must appear only once in active. The step appends its new K/V to its paged cache. The caller owns
// the returned buffer (Free it). Use Decode for greedy tokens directly.
func (d *batchedLlamaF16) Logits(active []gpudecode.BatchSequence, toks []int32) (gpudecode.BatchLogits, error) {
	out, err := d.logits(active, toks)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (d *batchedLlamaF16) logits(active []gpudecode.BatchSequence, toks []int32) (*DeviceF32, error) {
	B := len(active)
	if B == 0 || B > d.maxSeqs || len(toks) != B {
		return nil, fmt.Errorf("cuda: Logits: %d sequences and %d tokens for a batch capacity of %d", B, len(toks), d.maxSeqs)
	}
	seen := make(map[*SeqKV]struct{}, B)
	for b, item := range active {
		seq, ok := item.(*batchedLlamaSeq)
		if !ok || seq == nil {
			return nil, fmt.Errorf("cuda: Logits: invalid batch sequence at row %d", b)
		}
		if len(seq.kv) == 0 || len(seq.kv) != len(d.layers) {
			return nil, fmt.Errorf("cuda: Logits: sequence at row %d has %d KV layers, want %d", b, len(seq.kv), len(d.layers))
		}
		// Reserve only after every sequence has passed validation. Even an invalid
		// final row must leave earlier rows' page tables untouched.
		for li, kv := range seq.kv {
			if kv == nil || kv.pool != d.pools[li] {
				return nil, fmt.Errorf("cuda: Logits: sequence at row %d has invalid KV pool for layer %d", b, li)
			}
		}
		first := seq.kv[0]
		if first.Len() >= d.maxLen || toks[b] < 0 || int(toks[b]) >= d.vocab {
			return nil, fmt.Errorf("cuda: Logits: token or context out of range at row %d", b)
		}
		if _, ok := seen[first]; ok {
			return nil, fmt.Errorf("cuda: Logits: repeated sequence at row %d", b)
		}
		seen[first] = struct{}{}
	}
	xf, err := d.embed(toks)
	if err != nil {
		return nil, fmt.Errorf("cuda: embed: %w", err)
	}
	x, err := F16FromF32(xf)
	xf.Free()
	if err != nil {
		return nil, err
	}
	defer x.Free()
	layerSeqs := make([]*SeqKV, B)
	for li, l := range d.layers {
		for b := range active {
			layerSeqs[b] = active[b].(*batchedLlamaSeq).kv[li]
			if err := layerSeqs[b].Reserve1(); err != nil {
				return nil, err
			}
		}
		dh, err := NewDeviceF16(B, d.dim)
		if err != nil {
			return nil, err
		}
		if err := x.RMSNormInto(l.gA, d.eps, dh); err != nil {
			dh.Free()
			return nil, err
		}
		dq, err := l.wq.MatMulF16(dh)
		if err != nil {
			dh.Free()
			return nil, err
		}
		dk, err := l.wk.MatMulF16(dh)
		if err != nil {
			dh.Free()
			dq.Free()
			return nil, err
		}
		dv, err := l.wv.MatMulF16(dh)
		dh.Free()
		if err != nil {
			dq.Free()
			dk.Free()
			return nil, err
		}
		view, err := d.pools[li].UploadBatchView(layerSeqs)
		if err != nil {
			dq.Free()
			dk.Free()
			dv.Free()
			return nil, err
		}
		// Both projections use the same positions that append will write into.
		err = dq.RoPEAtBatchLengths(view, d.invDev, d.heads, d.posDiv)
		if err == nil {
			err = dk.RoPEAtBatchLengths(view, d.invDev, d.kv, d.posDiv)
		}
		if err != nil {
			view.Free()
			dq.Free()
			dk.Free()
			dv.Free()
			return nil, err
		}
		dkf, err := dk.ToF32()
		dk.Free()
		if err != nil {
			view.Free()
			dq.Free()
			dv.Free()
			return nil, err
		}
		dvf, err := dv.ToF32()
		dv.Free()
		if err != nil {
			view.Free()
			dq.Free()
			dkf.Free()
			return nil, err
		}
		pool := d.pools[li]
		if d.int8KV {
			err = pool.AppendBatchedDevI8(dkf, dvf, view)
		} else {
			err = pool.AppendBatchedDev(dkf, dvf, view)
		}
		dkf.Free()
		dvf.Free()
		if err == nil {
			err = view.BumpLens(1)
		}
		if err != nil {
			dq.Free()
			view.Free()
			return nil, err
		}
		da16, err := d.attention(pool, dq, view)
		dq.Free()
		view.Free()
		if err != nil {
			return nil, err
		}
		tmp, err := l.wo.MatMulF16(da16)
		da16.Free()
		if err != nil {
			return nil, err
		}
		err = x.Add(tmp)
		tmp.Free()
		if err != nil {
			return nil, err
		}
		dh2, err := NewDeviceF16(B, d.dim)
		if err != nil {
			return nil, err
		}
		if err := x.RMSNormInto(l.gF, d.eps, dh2); err != nil {
			dh2.Free()
			return nil, err
		}
		dg, err := l.wg.MatMulF16(dh2)
		if err != nil {
			dh2.Free()
			return nil, err
		}
		du, err := l.wu.MatMulF16(dh2)
		dh2.Free()
		if err != nil {
			dg.Free()
			return nil, err
		}
		err = dg.SwiGLU(du)
		du.Free()
		if err != nil {
			dg.Free()
			return nil, err
		}
		tmp2, err := l.wd.MatMulF16(dg)
		dg.Free()
		if err != nil {
			return nil, err
		}
		err = x.Add(tmp2)
		tmp2.Free()
		if err != nil {
			return nil, err
		}
	}
	x32, err := x.ToF32()
	if err != nil {
		return nil, err
	}
	nh, err := x32.RMSNormTo(d.fnorm, d.eps)
	x32.Free()
	if err != nil {
		return nil, err
	}
	lg, err := d.outW.MatMulDevice(nh)
	nh.Free()
	if err != nil {
		return nil, err
	}
	// Commit all layers together. A failed step can overwrite its reserved slots on retry.
	for _, seq := range active {
		for _, kv := range seq.(*batchedLlamaSeq).kv {
			kv.Advance(1)
		}
	}
	return lg, nil
}

func (d *batchedLlamaF16) embed(tokens []int32) (*DeviceF32, error) {
	if d.gatherEmbedding == nil {
		return d.emb.Embed(tokens)
	}
	input := make([]float32, len(tokens)*d.dim)
	if err := d.gatherEmbedding(tokens, input); err != nil {
		return nil, err
	}
	x, err := NewDeviceF32(len(tokens), d.dim)
	if err != nil {
		return nil, err
	}
	if err := x.UploadF32(input); err != nil {
		x.Free()
		return nil, err
	}
	return x, nil
}

func (d *batchedLlamaF16) attention(pool *PagedKVPool, q *DeviceF16, view *PagedBatchView) (*DeviceF16, error) {
	if !d.int8KV {
		return pool.BatchedDecodeAttnViewGQAQio(q, view, d.heads, d.kv)
	}
	query, err := q.ToF32()
	if err != nil {
		return nil, err
	}
	defer query.Free()
	out, err := pool.BatchedDecodeAttnViewGQAI8(query, view, d.heads, d.kv)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	return F16FromF32(out)
}

// Decode runs one ragged batched decode step and returns the greedy (argmax) next token for each
// sequence, computed on-device (only B ints cross to the host). Appends each sequence's K/V.
func (d *batchedLlamaF16) Decode(active []gpudecode.BatchSequence, toks []int32) ([]int32, error) {
	lg, err := d.logits(active, toks)
	if err != nil {
		return nil, err
	}
	defer lg.Free()
	lg16, err := F16FromF32(lg)
	if err != nil {
		return nil, err
	}
	defer lg16.Free()
	return lg16.BatchArgmax()
}
